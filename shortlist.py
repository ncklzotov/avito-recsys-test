"""Build a shared, time-safe feature matrix for training and serving."""

import argparse
import time
from pathlib import Path

from retrieve import connect


def prepare(db):
    sql = db.execute
    sql("""CREATE OR REPLACE TABLE local_top AS
        SELECT m,r,l,i FROM pool JOIN demand USING(i)
        QUALIFY row_number() OVER(PARTITION BY m,r,l ORDER BY
            (contacts*10+favorites*2+popularity)*exp(-fresh/86400.) DESC,i)<=40""")
    sql("""CREATE OR REPLACE TABLE activity AS
        SELECT u,m,r,i,blocked,last_age,first_age,interactions,fav,l,
            row_number() OVER(PARTITION BY u,m,r ORDER BY last_age,i) recent,
            count(*) OVER(PARTITION BY u,m,r) breadth,
            sum(blocked::INT) OVER(PARTITION BY u,m,r) sent,
            count(fav) OVER(PARTITION BY u,m,r) saved
        FROM personal JOIN pool USING(m,r,i)""")
    sql("""CREATE OR REPLACE TABLE places AS
        SELECT u,m,r,l,count(*) visits,min(last_age) last_local,sum(blocked::INT) sent_local
        FROM activity GROUP BY ALL""")
    sql("""CREATE OR REPLACE TABLE collab AS
        SELECT *, row_number() OVER(PARTITION BY g ORDER BY affinity DESC,i) peer_rank,
        affinity / max(affinity) OVER(PARTITION BY g) strength FROM paths""")
    sql("""CREATE OR REPLACE TABLE trend AS
        SELECT i, count(*) FILTER(age<=21600) newest,
        count(*) FILTER(age<=21600 AND e='first_text_message') hot_contacts,
        max(age) oldest FROM past WHERE age<=604800 GROUP BY i""")
    sql("""CREATE OR REPLACE TABLE requests AS
        SELECT q.*,g, row_number() OVER(ORDER BY q.u,q.a)::INT gid,
          z.interactions anchor_clicks,z.blocked anchor_sent,z.fav anchor_fav,
          z.breadth,z.sent,z.saved,z.recent anchor_recent
        FROM queries q JOIN intent USING(u,m,r)
        LEFT JOIN activity z ON q.u=z.u AND q.a=z.i""")


def prior_features(db, day):
    """Rank the smaller anchor-specific union for the requests in q."""
    sql = db.execute
    sql("""CREATE OR REPLACE TEMP TABLE prior_candidates AS
        WITH sources AS (
          SELECT gid,i,0 n,0 p FROM q JOIN personal USING(u,m,r) WHERE NOT blocked
          UNION ALL SELECT gid,i,n,0 FROM q JOIN neighbors USING(a,m,r)
          UNION ALL SELECT gid,i,0,p FROM q JOIN popular USING(m,r)
          UNION ALL SELECT gid,i,0,0 FROM q JOIN local_top USING(m,r,l)
          UNION ALL SELECT gid,i,0,0 FROM q JOIN collab USING(g)
        ) SELECT gid,i,max(n) n,max(p) pop FROM sources GROUP BY ALL""")
    # Preserve mandatory eligibility even when event and catalog metadata differ.
    sql("""CREATE OR REPLACE TEMP TABLE shortlist AS
      WITH features AS (
        SELECT gid,i,n,last_age,first_age,interactions,fav,recent,popularity,
          contacts,favorites,view_count,fresh,(q.l=pool.l)::INT local_match,
          anchor_age,last_age-anchor_age delta,anchor_clicks,anchor_sent::INT anchor_contact,
          anchor_fav,anchor_recent,q.breadth,q.sent,q.saved,
          affinity,support,peer_contact,peer_rank,strength,
          coalesce(3.0*exp(-last_age/43200.)+0.38*ln(interactions+1)
                +coalesce(2.2*exp(-fav/259200.),0),0)
            +0.85*ln(1+n)+0.32*ln(1+coalesce(popularity,0))
            +0.55*(q.l=pool.l)::INT score
        FROM prior_candidates JOIN q USING(gid) JOIN pool USING(i,m,r)
        LEFT JOIN activity h USING(u,m,r,i)
        LEFT JOIN demand USING(i) LEFT JOIN collab USING(g,i)
        WHERE a<>i AND NOT coalesce(blocked,false)
      )
      SELECT *,row_number() OVER(PARTITION BY gid ORDER BY
         score + coalesce(3.6-0.60*ln(peer_rank),0)
         +coalesce(1.0*exp(-fresh/28800.),0)
         +coalesce(0.35*ln(1+contacts),0)
         +coalesce(2.5*exp(-last_age/172800.),0) DESC,i) pos
      FROM features QUALIFY pos<=128""")
    target = ",list_contains(q.truth,s.i)::INT AS target" if day else ""
    return f"""
        SELECT s.*,visits,last_local,sent_local,newest,hot_contacts,oldest,
          contacts/(view_count+8.) AS conversion,peer_contact/(support+0.000001) peer_rate
          {target}
        FROM shortlist s JOIN q USING(gid) JOIN pool p ON p.i=s.i
        LEFT JOIN places v ON v.u=q.u AND v.m=q.m AND v.r=q.r AND v.l=p.l
        LEFT JOIN trend t ON t.i=s.i
        ORDER BY gid,pos
    """


def build(db, day):
    start = time.monotonic()
    sql = db.execute
    prepare(db)
    batches = 64 if day == 0 else 8
    folder = Path(f"outputs/features{day}")
    folder.mkdir(exist_ok=True)
    for batch in range(batches):
        sql(
            f"CREATE OR REPLACE TEMP TABLE q AS FROM requests WHERE hash(u)%{batches}={batch}"
        )
        query = prior_features(db, day)
        sql(f"""COPY ({query}) TO '{folder.as_posix()}/{batch}.parquet'
            (FORMAT PARQUET, COMPRESSION ZSTD)""")
        if (batch + 1) % 4 == 0:
            print("Features", batch + 1, round(time.monotonic() - start), flush=True)
    if day >= 2:
        sql(f"""COPY (SELECT * EXCLUDE(i) FROM '{folder.as_posix()}/*.parquet'
            QUALIFY max(target) OVER(PARTITION BY gid)>0 ORDER BY gid,pos)
            TO 'outputs/learn{day}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", type=int)
    args = parser.parse_args()
    with connect(args.day) as db:
        build(db, args.day)
