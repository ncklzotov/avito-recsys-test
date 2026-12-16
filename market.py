"""Context-aware reranking using market depth and individual timing baselines."""

import argparse
import zipfile
from pathlib import Path
from time import monotonic

from retrieve import connect

CORE = """(coalesce(recent<=24,false) OR coalesce(peer_rank<=48,false)
    OR coalesce(short_pos<=32,false) OR coalesce(rising_pos<=16,false))"""


def prepare(db):
    sql = db.execute
    sql("""CREATE TEMP TABLE market AS SELECT m,r,
        count(*)::INT market_edges, countif(action=3)::INT market_messages,
        countif(action=2)::INT market_saves, countif(age<=86400)::INT market_today,
        countif(age<=21600)::INT market_now, countif(age<=86400 AND action=3)::INT sent_today,
        countif(age<=21600 AND action=3)::INT sent_now,
        countif(action=3 AND clicks<=2)::INT quick_msgs,
        countif(clicks>1)::INT revisits
        FROM edges GROUP BY m,r""")
    sql("""CREATE TEMP TABLE anchor_info AS
        SELECT g,x.u,x.m,x.r,x.a,
            a.interactions anchor_interactions,a.blocked::INT anchor_blocked,
            a.fav anchor_fav,a.recent anchor_recent,d.watch anchor_watch,
            d.last_gap anchor_last_gap,d.open_age anchor_open,
            v.reach anchor_reach,v.messaged anchor_messages,v.heat anchor_heat,
            v.liked anchor_likes,v.today anchor_visitors
        FROM contexts x LEFT JOIN activity a ON a.u=x.u AND a.i=x.a
        LEFT JOIN behavior d ON d.u=x.u AND d.i=x.a
        LEFT JOIN audience v ON v.i=x.a""")
    sql("""CREATE TEMP TABLE preference AS
        SELECT g,countif(p.last_age<=21600) AS touched_6h,
          countif(p.blocked AND p.last_age<=21600) AS contacted_6h,
          countif(p.fav<=21600) AS saved_6h,
          max(p.last_age) FILTER(p.last_age<=21600) AS session_start,
          sum(coalesce(d.watch,0)) AS total_watch, max(d.watch) AS max_watch,
          avg(ln(1+v.reach)) AS log_reach, avg(ln(1+v.messaged)) AS log_messages,
          avg(ln(1+v.reach)) FILTER(p.blocked) AS sent_reach,
          avg(ln(1+v.reach)) FILTER(p.fav IS NOT NULL) AS saved_reach,
          avg(v.messaged/(5+v.reach)) mean_rate,
          avg(ln(1+v.reach)) FILTER(p.last_age<=21600) AS recent_reach,
          avg(ln(1+v.heat)) AS log_heat
        FROM contexts c JOIN personal p USING(u,m,r)
        LEFT JOIN audience v USING(i) LEFT JOIN behavior d USING(u,i)
        GROUP BY g""")


def expanded(source, train, *, relation=False, cached_scores=False):
    # Exclude old model margins, labels and all raw or original group ids.
    exclude = (
        "i,g,target"
        if train
        else "i,g"
        if not cached_scores
        else "i,g,gid,score,known,point,pair,ap,aq"
    )
    label = ",f.target" if train else ""
    if relation:
        if source != "candidates":
            raise ValueError(source)
        origin = "candidates"
    else:
        origin = f"'{source}'"
    return f"""SELECT f.g,f.i{label}, f.* EXCLUDE({exclude}),
        p.* EXCLUDE(g),a.* EXCLUDE(g,u,m,r,a),b.* EXCLUDE(m,r),
        (b.market_messages+1)/(b.market_edges+20) market_conversion,
        (b.quick_msgs+1)/(b.market_messages+2) quick_market,
        (b.sent_today+2)/(b.market_today+20) recent_market,
        (b.sent_now+2)/(b.market_now+20) now_market,
        (f.today+1)/(b.market_today+20) today_share,
        (f.now6+1)/(b.market_now+20) share6,
        (f.leads_day+1)/(b.sent_today+10) contact_share,
        (f.messaged+1)/(b.market_messages+10) all_share,
        (f.messaged+5*market_conversion)/(f.reach+5) posterior,
        posterior/market_conversion relative_rate,
        (f.direct+1)/(f.messaged+2) quick_item,
        (f.reach+1)/(a.anchor_reach+1) anchor_ratio,
        abs(ln(anchor_ratio)) anchor_distance,
        ln(f.reach+1)-p.log_reach reach_diff,
        ln(f.reach+1)-p.recent_reach recent_diff,
        ln(f.reach+1)-p.saved_reach save_diff,
        ln(f.reach+1)-p.sent_reach sent_diff,
        ln(f.heat+1)-p.log_heat heat_diff,
        ln(f.messaged+1)-p.log_messages msg_diff,
        f.buyer_rate-p.mean_rate rate_diff,
        f.watch/(p.max_watch+1) watch_ratio, f.watch/(p.total_watch+1) watch_frac,
        f.fav-f.anchor_age save_delay, f.last_age-f.anchor_age last_delay,
        f.first_age-f.last_age span_age,
        f.last_age-p.session_start session_gap, f.fav-p.session_start fav_session_gap,
        f.view_count/(1+f.reach) viewer_repeats, f.contacts/(1+f.messaged) contact_repeats,
        f.visits/(f.breadth+1) place_ratio,
        f.sent_local/(f.sent+1) local_share,
        f.last_age-a.anchor_fav vs_anchor_save,
        f.fav+f.last_age fav_and_view,
        f.last_age/(1+f.anchor_age) time_ratio,
        f.last_age-f.since_lead msg_change,
        f.fav-f.since_signal signal_change,
        f.hot_contacts/(b.sent_now+1) hot_share,
        f.last_age-f.fresh since_item,
        f.peer_contact/(1+f.messaged) contact_support,
        f.support/sqrt(1+f.reach) adjusted_support
        FROM {origin} f JOIN anchor_info a USING(g) JOIN market b USING(m,r)
        LEFT JOIN preference p USING(g)"""


def pack(db, day, retained=False):
    assert day >= 2
    prepare(db)
    key = "retained" if retained else "market"
    folder = Path(f"outputs/{key}_train")
    folder.mkdir(exist_ok=True)
    if retained:
        from scoring import load_models, predict

        selectors = load_models()
    for part in range(8):
        source = f"outputs/visits{day}_{part}.parquet"
        query = expanded(source, True)
        selection = f"""
            SELECT g,i FROM '{source}'
            WHERE target=1 OR {CORE} OR hash(g,i)%12=0"""
        if retained:
            # Use exactly the selector from inference. Its margins are
            # excluded from the training data along with raw identifiers.
            rows = predict(db, f"FROM '{source}'", selectors)
            db.register("ranked", rows)
            selection = """SELECT g,i FROM ranked
                QUALIFY row_number() OVER(PARTITION BY g ORDER BY point DESC,i)<=128"""
        db.execute(f"""COPY (SELECT x.* EXCLUDE(i) FROM ({query}) x
            SEMI JOIN ({selection}) chosen USING(g,i)
            QUALIFY max(target) OVER(PARTITION BY g)>0
            ORDER BY g,i) TO '{folder.as_posix()}/train{day}_{part}.parquet'
            (FORMAT PARQUET,COMPRESSION ZSTD)""")
        if retained:
            db.unregister("ranked")
        print(day, part, flush=True)
    for k in range(2):
        destination = Path(f"outputs/{key}{day}_{k}.zip")
        with zipfile.ZipFile(destination, "w") as archive:
            for j in range(4 * k, 4 * k + 4):
                path = folder / f"train{day}_{j}.parquet"
                names = db.execute(
                    "FROM read_parquet(?) LIMIT 0", [str(path)]
                ).description
                assert not {c[0] for c in names}.intersection(
                    {
                        "gid",
                        "i",
                        "r",
                        "u",
                        "m",
                        "l",
                        "a",
                        "truth",
                        "score",
                        "point",
                        "pair",
                        "user_id",
                        "item_id",
                        "request_id",
                    }
                )
                archive.write(path, path.name)
        print(destination, destination.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained", action="store_true")
    parser.add_argument("days", type=int, nargs="+", choices=range(2, 10))
    start = monotonic()
    args = parser.parse_args()
    for day in args.days:
        with connect(day) as db:
            pack(db, day, args.retained)
        print("Seconds", round(monotonic() - start), flush=True)
