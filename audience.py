"""Pre-cutoff demand from distinct visitors and buyer return patterns."""

import argparse
from time import monotonic

from channels import build_batch
from retrieve import connect


def prepare(db):
    sql = db.execute
    sql("""CREATE OR REPLACE TEMP TABLE visitors AS
        SELECT u,count(*) n,countif(action=3) msgs,countif(action=2) saves
        FROM edges GROUP BY u""")
    sql("""CREATE OR REPLACE TABLE audience AS
        SELECT i,count(*) reach,countif(age<=86400) today,
        countif(age<=21600) now6,countif(age<=1800) now30,
        countif(age<=300) now5,countif(clicks>1) repeats,
        countif(action=3) messaged,countif(action=2) liked,
        countif(action=3 AND clicks<=2) direct,
        min(age) FILTER(action=3) since_lead,
        min(age) FILTER(action>=2) since_signal,
        min(age) FILTER(clicks=1) since_single,
        min(age) FILTER(clicks>1) since_repeat,
        sum(1/sqrt(2+n))::FLOAT focused,
        sum((action=3)::INT/sqrt(1+msgs))::FLOAT selective,
        sum((action=2)::INT/sqrt(1+saves))::FLOAT rare_save,
        sum(exp(-age/14400.)*(action=3)::INT/sqrt(1+msgs))::FLOAT lead_heat,
        sum(exp(-age/14400.)/sqrt(2+n))::FLOAT heat
        FROM edges JOIN visitors USING(u) GROUP BY i""")
    sql("""CREATE OR REPLACE TABLE habits AS
        WITH clicks AS (
        SELECT u,i,max(age) started,min(age) FILTER(e='first_text_message') msg,
          max(age) FILTER(e='favorite') saved_at
        FROM past SEMI JOIN queries USING(u) WHERE age<=864000 GROUP BY u,i)
        SELECT u,count(msg) sent10, countif(started-msg<=300) fast_contacts,
        countif(started-msg>21600) delayed, countif(saved_at>=msg) after_save,
        (countif(started-msg<=300)+1.)/(count(msg)+2) fast_share,
        avg(ln(1+started-msg)) log_wait
        FROM clicks GROUP BY u""")


def enrich(query):
    return f"""SELECT x.*,h.* EXCLUDE(u),b.* EXCLUDE(i),
        b.today/(2+b.reach) active_share,b.now6/(2+b.today) arrival_rate,
        b.messaged/(8+b.reach) buyer_rate,b.selective/(3+b.focused) quality,
        b.lead_heat/(1+b.heat) hot_rate,b.direct/(3+b.reach) quick_rate,
        b.repeats/(5+b.reach) revisit_rate,
        b.since_signal-x.anchor_age signal_gap,x.oldest-x.anchor_age visible_for
        FROM ({query}) x JOIN contexts c USING(g)
        LEFT JOIN habits h USING(u) LEFT JOIN audience b USING(i)"""


def materialize(db, day):
    start = monotonic()
    prepare(db)
    print("Visitor statistics", day, round(monotonic() - start), flush=True)
    if day == 0:
        return
    for part in range(8):
        if day == 1:
            query = f"""SELECT w.* FROM 'outputs/wide1/{part}.parquet' w
                JOIN (SELECT g,i FROM 'outputs/choices1/{part}.parquet' JOIN contexts USING(g)
                WHERE i<>a QUALIFY row_number() OVER(PARTITION BY g ORDER BY point DESC,i)<=128)
                USING(g,i)"""
        else:
            query = build_batch(db, day, part, 8)
        # Keep identifiers locally for replay. Export through pack() only.
        db.execute(f"""COPY (SELECT * EXCLUDE(is_anchor) FROM ({enrich(query)})
            WHERE is_anchor=0 ORDER BY g,i) TO 'outputs/visits{day}_{part}.parquet'
            (FORMAT PARQUET,COMPRESSION ZSTD)""")
        print(day, part, round(monotonic() - start), flush=True)


def pack(db, day):
    assert day in (2, 3)
    for part in range(4):
        paths = [f"outputs/visits{day}_{2 * part + j}.parquet" for j in range(2)]
        db.execute(f"""COPY (SELECT * EXCLUDE(i) FROM read_parquet({paths})
            QUALIFY max(target) OVER(PARTITION BY g)>0 ORDER BY g,i)
            TO 'outputs/anon{day}_{part}.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+", choices=range(4))
    args = parser.parse_args()
    for day in args.days:
        with connect(day) as db:
            materialize(db, day)
            if day >= 2:
                pack(db, day)
