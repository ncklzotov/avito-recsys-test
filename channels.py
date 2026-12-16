"""Merge retrieval sources before truncation, once per buyer and catalog group."""

import argparse
from pathlib import Path
from time import monotonic

from retrieve import connect


def prepare(db, day):
    sql = db.execute
    latest = (
        """SELECT u,m,r,a,l,-t anchor_age FROM anchors JOIN inventory ON a=i
                QUALIFY row_number() OVER(PARTITION BY u,m,r ORDER BY t DESC,a)=1"""
        if day
        else """
                SELECT u,m,r,a,l,anchor_age FROM requests"""
    )
    sql(f"""CREATE OR REPLACE TABLE contexts AS SELECT g,u,m,r,a,l,anchor_age
        FROM intent JOIN ({latest}) USING(u,m,r)""")
    assert (
        sql("SELECT count(*),count(distinct g) FROM contexts").fetchone()
        == (sql("SELECT count(*) FROM intent").fetchone()[0],) * 2
    )
    sql("""CREATE OR REPLACE TABLE bursts AS
        SELECT i,count(*) FILTER(age<=3600) last_hour,
          count(*) FILTER(age<=3600 AND e='first_text_message') leads_hour,
          count(*) FILTER(age<=86400) day_volume,
          count(*) FILTER(age<=86400 AND e='first_text_message') leads_day
        FROM past WHERE age<=86400 GROUP BY i""")
    sql("""CREATE OR REPLACE TABLE rising AS
        SELECT m,r,i,row_number() OVER(PARTITION BY m,r ORDER BY
          (1+last_hour+4*leads_hour+0.1*newest+hot_contacts)/
          sqrt(20+day_volume)*exp(-fresh/7200.) DESC,i) rising_pos
        FROM pool JOIN bursts USING(i) JOIN demand USING(i) JOIN trend USING(i)
        QUALIFY rising_pos<=60""")
    sql("""CREATE OR REPLACE TABLE short_links AS
        SELECT *,near/max(near) OVER(PARTITION BY g) near_ratio,
        row_number() OVER(PARTITION BY g ORDER BY near DESC,i) short_pos
        FROM sessions""")
    sql("""CREATE OR REPLACE TABLE profiles AS
        SELECT u,m,r,count(*) breadth,count(fav) saved,
          sum(blocked::INT) sent,
          max(interactions) most_actions,min(fav) min_fav,
          min(last_age) FILTER(blocked) latest_sent
        FROM personal GROUP BY ALL""")


def build_batch(db, day, batch, batches, *, partitioned=True, extra=False):
    sql = db.execute
    sql(
        f"CREATE OR REPLACE TEMP TABLE qc AS FROM contexts WHERE hash(u)%{batches}={batch}"
    )
    if not day and partitioned:
        for name in ("collab", "short_links"):
            sql(
                f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * EXCLUDE(shard) FROM split_{name} WHERE shard={batch}"
            )
    sql("""CREATE OR REPLACE TEMP TABLE unioned AS WITH sources AS (
        SELECT g,i FROM qc JOIN activity USING(u,m,r) WHERE NOT blocked
        UNION ALL SELECT g,i FROM qc JOIN collab USING(g)
        UNION ALL SELECT g,i FROM qc JOIN short_links USING(g)
        UNION ALL SELECT g,i FROM qc JOIN popular USING(m,r)
        UNION ALL SELECT g,i FROM qc JOIN local_top USING(m,r,l)
        UNION ALL SELECT g,i FROM qc JOIN neighbors USING(a,m,r)
        UNION ALL SELECT g,i FROM qc JOIN rising USING(m,r)
        ) SELECT DISTINCT g,i FROM sources""")
    if extra:
        # Keep new rows separate so experiments can replay the frozen pool.
        sql("""CREATE OR REPLACE TEMP TABLE additions AS
            SELECT g,i FROM extra_items SEMI JOIN qc USING(g)
            ANTI JOIN unioned USING(g,i)""")
        sql("INSERT INTO unioned FROM additions")
    # Score the latest anchor too, since an older validation request can recommend it.
    sql("""CREATE OR REPLACE TEMP TABLE raw AS
        SELECT g,i,q.u,q.m,q.r,q.a,q.anchor_age,(q.l=p.l)::INT local_match,p.l,
          h.interactions,h.last_age,h.first_age,h.recent,h.fav,
          c.peer_rank,c.affinity,c.strength,c.support,c.peer_contact,
          c.peer_contact/(c.support+0.000001) peer_rate,
          k.short_pos,k.near_ratio,k.near,k.leads,k.leads/(k.near+0.000001) lead_ratio,
          n.n transitions,b.rising_pos
        FROM unioned JOIN qc q USING(g) JOIN pool p USING(i,m,r)
        LEFT JOIN activity h USING(u,m,r,i)
        LEFT JOIN collab c USING(g,i) LEFT JOIN short_links k USING(g,i)
        LEFT JOIN neighbors n USING(a,m,r,i) LEFT JOIN rising b USING(m,r,i)
        WHERE NOT coalesce(h.blocked,false)""")
    sql("""CREATE OR REPLACE TEMP TABLE enriched_items AS SELECT x.*,
        d.contacts,d.favorites,d.view_count,d.popularity,d.fresh,
        t.newest,t.hot_contacts,t.oldest,b.last_hour,b.leads_hour,b.day_volume,b.leads_day,
        d.contacts/(d.view_count+8.) AS conversion,d.favorites/(1+d.view_count) save_rate,
        t.newest/(1+d.view_count) velocity,b.last_hour/(1+b.day_volume) burst,
        coalesce(b.leads_day,0)/(2+b.day_volume) day_rate,
        v.visits,v.last_local,v.sent_local,
        v.sent_local/(1+v.visits) local_contact_rate
        FROM raw x LEFT JOIN demand d USING(i) LEFT JOIN trend t USING(i)
        LEFT JOIN bursts b USING(i) LEFT JOIN places v USING(u,m,r,l)""")
    label = ", (y.i IS NOT NULL)::INT AS target" if day else ""
    join = "LEFT JOIN labels y USING(u,m,r,i)" if day else ""
    return f"""SELECT x.* EXCLUDE(u,m,r,a,l), (x.a=x.i)::INT is_anchor,
         p.* EXCLUDE(u,m,r),d.* EXCLUDE(u,i),s.* EXCLUDE(u),
         x.last_age-x.fav last_vs_fav,x.fav-s.previous_message save_vs_message,
         x.interactions/(1+p.breadth) repeat_share,x.last_age-s.latest idle,
         x.interactions/(1+p.most_actions) personal_share,
         x.fav-p.min_fav fav_gap,x.last_age-p.latest_sent contact_gap
         {label}
         FROM enriched_items x LEFT JOIN profiles p USING(u,m,r)
         LEFT JOIN behavior d USING(u,i) LEFT JOIN style s USING(u)
         {join}"""


def materialize(db, day):
    folder = Path(f"outputs/wide{day}")
    folder.mkdir(exist_ok=True)
    start = monotonic()
    prepare(db, day)
    for batch in range(8):
        query = build_batch(db, day, batch, 8)
        if day >= 2:
            query = f"""SELECT * EXCLUDE(i,is_anchor) FROM ({query}) WHERE is_anchor=0
                QUALIFY max(target) OVER(PARTITION BY g)>0 ORDER BY g,i"""
        db.execute(
            f"COPY ({query}) TO '{folder.as_posix()}/{batch}.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)"
        )
        print(day, batch, round(monotonic() - start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", type=int, choices=[1, 2, 3])
    args = parser.parse_args()
    with connect(args.day) as db:
        materialize(db, args.day)
