"""Cross-item timing and buyer-relative evidence from strictly historical events."""

import market

# Keep the hard pool and a uniform sample of its complement during training.
# An inverse inclusion weight restores the expected full-pool loss.
PRIOR = """4*coalesce(exp(-last_age/172800.)/sqrt(recent),0)+2.5*if(fav is null,0,exp(-fav/604800.))+coalesce(2.2*strength,0)+coalesce(1.7*near_ratio,0)+coalesce(1.2/sqrt(peer_rank),0)+coalesce(1/sqrt(short_pos),0)+coalesce(0.25*exp(-fresh/64800.)*ln(1+contacts+0.15*favorites),0)+0.1*local_match"""


def setup(db):
    market.prepare(db)
    seed_paths(db)
    buyer_context(db)


def seed_paths(db):
    sql = db.execute
    sql("""CREATE TEMP TABLE roots AS
        SELECT g,u,m,r,i,recent,blocked,fav,last_age,
            (1+0.3*blocked::INT+0.3*(fav IS NOT NULL)::INT)
            * exp(-last_age/172800.)/sqrt(recent) w
        FROM contexts JOIN activity USING(u,m,r) WHERE recent<=16""")
    # Keep the query buyer out of all peer paths. Collapsing to a peer before
    # aggregation prevents a prolific buyer from contributing many votes.
    sql("""CREATE TEMP TABLE bridges AS
        SELECT g,s.u buyer,e.u,m,r,s.i seed,e.age seed_age,s.recent,
            s.blocked contacted,s.fav IS NOT NULL saved,
            s.w/sqrt(3+reach) weight,e.action source_action
        FROM roots s JOIN edges e USING(m,r,i)
        JOIN audience USING(i) WHERE s.u<>e.u""")


def buyer_context(db):
    sql = db.execute
    sql("""CREATE TEMP TABLE personal_ranks AS
        WITH clicks AS (
          SELECT g,i,p.last_age,p.fav,p.interactions,p.first_age,p.blocked,
            coalesce(d.watch,0) watch_seconds,d.dwell,d.open_age,d.last_view,
            d.views24, d.repeat_visits
          FROM contexts c JOIN personal p USING(u,m,r) LEFT JOIN behavior d USING(u,i)
        )
        SELECT g,i,
          count(*) FILTER(fav IS NOT NULL) OVER (PARTITION BY g ORDER BY fav,i) save_position,
          count(*) FILTER(blocked) OVER (PARTITION BY g ORDER BY last_age,i) messages_after,
          count(*) FILTER(NOT blocked) OVER (PARTITION BY g ORDER BY last_age,i) available_position,
          rank() OVER(PARTITION BY g ORDER BY watch_seconds DESC) time_position,
          rank() OVER(PARTITION BY g ORDER BY interactions DESC) interaction_position,
          rank() OVER(PARTITION BY g ORDER BY first_age) entry_position,
          last_age-lag(last_age) OVER(PARTITION BY g ORDER BY last_age,i) following_gap,
          lead(last_age) OVER(PARTITION BY g ORDER BY last_age,i)-last_age previous_gap,
          last_view-fav view_to_save,
          watch_seconds/(1+sum(watch_seconds) OVER(PARTITION BY g)) time_fraction,
          sum((fav IS NOT NULL AND NOT blocked)::int) OVER(PARTITION BY g) open_saves,
          max(watch_seconds) FILTER(blocked) OVER(PARTITION BY g) sent_watch,
          avg(watch_seconds) FILTER(fav IS NOT NULL) OVER(PARTITION BY g) saved_watch,
          count(*) FILTER(first_age<=86400) OVER(PARTITION BY g) entered_today,
          count(*) FILTER(first_age>=86400 AND last_age<=86400) OVER(PARTITION BY g) returned_today
        FROM clicks""")
    # Location preference pools all categories for the current buyer. It
    # uses no raw location, item, category or user ID as a model input.
    sql("""CREATE TEMP TABLE buyer_area AS
        SELECT u,l,count(*) area_events,count(distinct i) area_items,
            countif(e='first_text_message') area_contacts,
            countif(e='favorite') area_saves,min(age) area_age,
            countif(age<=21600) area_recent
        FROM past SEMI JOIN contexts USING(u) WHERE age<=864000 GROUP BY u,l""")


def graph_batch(db, batch, total):
    db.execute(f"""CREATE OR REPLACE TEMP TABLE dynamics AS
        WITH paths AS (
            SELECT s.g,e.u,e.i,s.seed,e.action,s.source_action,e.age,
                seed_age-e.age dt,s.weight,s.recent,s.contacted,s.saved
            FROM (FROM bridges WHERE hash(buyer)%{total}={batch}) s
            JOIN edges e USING(u,m,r) SEMI JOIN scope USING(g,i)
            WHERE e.i<>seed
        ), peers AS (
            SELECT g,i,u,max(action) AS action,min(age) age,
                min(abs(dt)) gap,min(abs(dt)) FILTER(recent=1) root_gap,
                max(weight) strongest,count(*) overlap_n,
                bool_or(contacted) shared_contact,bool_or(saved) shared_save,
                bool_or(source_action=3) seed_message,
                bool_or(dt BETWEEN 1 AND 1800) forward_step,
                bool_or(dt BETWEEN -1800 AND -1) backward_step,
                sum(weight/(1+abs(dt)/120.)) score,
                sum(weight/(1+abs(dt)/120.)*if(dt>0,1,0)) forward_score
            FROM paths GROUP BY g,i,u
        )
        SELECT g,i,count(*) voters,sum(overlap_n) paths_n,max(overlap_n) max_overlap,
            countif(overlap_n>=2) multi_seed,countif(overlap_n>=5) strong_peers,
            countif(action=3) votes_sent,countif(action=2) votes_saved,
            countif(shared_contact) via_message,countif(shared_save) via_save,
            countif(seed_message) peer_contacted_seed,
            countif(forward_step) following_peers,countif(backward_step) preceding_peers,
            countif(forward_step AND action=3) following_contacts,
            countif(gap<=60) minute_peers,countif(gap<=600) ten_min_peers,
            countif(gap<=3600) hour_peers,countif(root_gap<=600) from_anchor,
            countif(age<=21600) active_peers, countif(age<=86400 AND gap<=600) fresh_peers,
            min(gap) closest,min(root_gap) anchor_closest,min(age) last_peer,
            min(age) FILTER(action=3) last_peer_message,
            max(strongest)::FLOAT best_seed,max(score)::FLOAT best_path,
            sum(score)::FLOAT path_sum,sum(forward_score)::FLOAT path_forward,
            sum(score*exp(-age/86400.))::FLOAT path_heat,
            sum(score) FILTER(action=3)::FLOAT lead_path,
            sum(overlap_n*overlap_n*strongest)::FLOAT concentrated
        FROM peers GROUP BY g,i""")


def prepare_scope(db, query, train):
    sql = db.execute
    if train:
        # Sampling happens after the prior rank has been computed on the full union.
        sql(f"""CREATE OR REPLACE TEMP TABLE candidates AS
            WITH ranked AS (SELECT *,row_number() OVER(PARTITION BY g ORDER BY
                {PRIOR} DESC,i) priority FROM ({query}))
            SELECT * EXCLUDE(priority),if(priority<=56 OR target=1,1,16) sample_weight
            FROM ranked WHERE priority<=56 OR target=1 OR hash(g,i,473)%16=0""")
    else:
        sql(f"CREATE OR REPLACE TEMP TABLE candidates AS {query}")
    sql("CREATE OR REPLACE TEMP TABLE scope AS SELECT g,i FROM candidates")


def expand():
    base = market.expanded("candidates", False, relation=True)
    return f"""WITH core AS ({base})
        SELECT x.*,d.* EXCLUDE(g,i),p.* EXCLUDE(g,i),a.* EXCLUDE(u,l),
            voters/(3+reach) reach_overlap,
            multi_seed/(1+voters) peer_depth,
            (votes_sent+1)/(voters+10) peer_conversion,
            votes_sent/(1+messaged) lead_overlap,
            following_peers/(1+hour_peers) direction_share,
            ten_min_peers/(1+reach) close_overlap,
            path_heat/(1+heat) local_heat,
            path_sum/(1+focused) weighted_overlap,
            path_forward/(1e-6+path_sum) direction_weight,
            best_path/(1e-6+path_sum) dominant_peer,
            (via_message+1)/(sent+2) contact_transfer,
            (via_save+1)/(saved+2) save_transfer,
            path_sum/(1+reach) mean_path,
            x.now5/(2+x.now30) acceleration,
            (x.now30+1)/(2+x.now6) half_hour_share,
            (x.today+1)/(x.reach+2) recent_fraction,
            (x.likes_to_messages+1)/(x.likes+2) buyer_save_rate,
            (x.messaged+1)/(x.repeats+3) repeat_conversion,
            (x.direct+1)/(x.reach+10) instant_conversion,
            (x.saved_6h+1)/(x.saved+2) recent_saves,
            x.fav-x.first_age save_offset,
            x.fav-x.latest idle_since_save,
            x.watch/(1+saved_watch) compared_to_saved,
            x.watch/(1+sent_watch) compared_to_sent,
            x.first_age-x.latest_sent entry_contact_gap,
            x.last_view-x.anchor_age view_to_anchor,
            x.views6/(1+x.views24) recent_attention,
            x.latest_save-x.anchor_age last_save_to_anchor,
            area_contacts/(1+area_items) area_conversion,
            area_events/(1+weekly_items) area_fraction,
            area_items/(1+area_events) area_variety,
            area_age-x.anchor_age area_gap
        FROM core x
        JOIN contexts c USING(g)
        JOIN pool cat ON cat.i=x.i
        LEFT JOIN dynamics d ON d.g=x.g AND d.i=x.i
        LEFT JOIN personal_ranks p ON p.g=x.g AND p.i=x.i
        LEFT JOIN buyer_area a ON a.u=c.u AND a.l=cat.l"""
