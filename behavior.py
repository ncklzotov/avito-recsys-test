"""Use only completed pre-cutoff events to characterize returns and dwell."""

import argparse
from time import monotonic

import view_ties
from retrieve import connect


def prepare(db, ties=None):
    sql = db.execute
    sql("""CREATE OR REPLACE TABLE seen AS WITH stream AS (
        SELECT u,i,e,age,
               age-lead(age) OVER (PARTITION BY u ORDER BY age DESC,i,e) gap,
               lag(age) OVER (PARTITION BY u,i ORDER BY age DESC,e)-age revisit
        FROM past SEMI JOIN queries USING(u) WHERE age<=604800
        )
        SELECT u,i,
          min(age) FILTER(e='view') last_view,
          min(age) FILTER(e='first_text_message') message_age,
          min(age) FILTER(e='favorite') save_age,
          max(gap) FILTER(e='view' AND gap<=600) dwell,
          sum(gap) FILTER(e='view' AND gap<=600)::INT watch,
          -- Duplicate views have whole-second timestamps. Retain the longest
          -- completed gap among views at the same most recent timestamp.
          arg_min(gap,age ORDER BY gap DESC) FILTER(e='view') last_gap,
          arg_min(gap,age ORDER BY gap ASC) FILTER(e='view') short_gap,
          min(age) FILTER(e='view' AND gap IS NULL) open_age,
          count(*) FILTER(e='view' AND age<=21600)::INT views6,
          count(*) FILTER(e='view' AND age<=86400)::INT views24,
          count(*) FILTER(revisit>=1800)::INT repeat_visits,
          max(revisit) longest_pause
        FROM stream GROUP BY u,i""")
    if ties is not None:
        view_ties.restore(db, ties)
    sql("""CREATE OR REPLACE TABLE style AS
        SELECT u,min(last_view) latest,min(message_age) previous_message,
          min(save_age) latest_save,count(*)::INT weekly_items,
          sum(views6)::INT activity6, sum(views24)::INT activity24,
          avg(dwell) usual_dwell,count(message_age)::INT messages,
          count(save_age)::INT likes,
          count(message_age) FILTER(save_age>=message_age)::INT likes_to_messages,
          avg(save_age-message_age) FILTER(save_age>=message_age) wait_after_save
        FROM seen GROUP BY u""")
    sql("""CREATE OR REPLACE TABLE behavior AS SELECT s.u,i,last_view,
        dwell,watch,last_gap,open_age,views6,views24,repeat_visits,longest_pause,
        (last_view-latest) since_latest,dwell/(1+usual_dwell) relative_dwell,
        last_view-previous_message from_message,
        last_view-save_age from_save,save_age-latest_save save_recency
        FROM seen s JOIN style USING(u)""")


def query(day, batch):
    return enrich(
        f"'outputs/features{day}/{batch}.parquet'",
        f"hash(u)%{8 if day else 64}={batch}",
    )


def enrich(source, predicate):
    return f"""WITH chosen AS (
        SELECT gid,u FROM requests WHERE {predicate}
        ), details AS (
        SELECT * FROM behavior WHERE {predicate}
        )
        SELECT f.*,d.* EXCLUDE(i,u),s.* EXCLUDE(u),
          f.last_age-f.fav last_vs_fav, f.fav-s.previous_message save_vs_message,
          f.interactions/(1+f.breadth) repeat_share,
          f.newest/(1+f.view_count) velocity,
          f.favorites/(1+f.view_count) save_rate,
          f.sent_local/(1+f.visits) local_contact_rate,
          (f.last_age-s.latest) idle
        FROM {source} f
        JOIN chosen USING(gid) LEFT JOIN details d USING(u,i)
        LEFT JOIN style s USING(u) ORDER BY gid,pos"""


def pack(db, day):
    # Remove original identifiers and retain only informative training lists.
    for batch in range(8):
        create = (
            "CREATE OR REPLACE TEMP TABLE enriched AS"
            if not batch
            else "INSERT INTO enriched"
        )
        db.execute(f"""{create} SELECT * EXCLUDE(i) FROM ({query(day, batch)})
                     QUALIFY max(target) OVER(PARTITION BY gid)>0""")
    for part in range(2):
        db.execute(f"""COPY (FROM enriched WHERE gid%2={part} ORDER BY gid,pos)
                  TO 'outputs/context{day}_{part}.parquet' (FORMAT PARQUET, COMPRESSION ZSTD)""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", type=int)
    args = parser.parse_args()
    start = monotonic()
    with connect(args.day) as db:
        prepare(db)
        if args.day >= 2:
            pack(db, args.day)
    print("Behavior", args.day, round(monotonic() - start), flush=True)
