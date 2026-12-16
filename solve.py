"""Run from the repository root with the extracted parquet files in data/."""
import argparse
import csv
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from metrics import evaluate

DAY = 86_400_000_000


def run(db, validation, train_day=None, model=None, snapshot=False):
    start = time.monotonic()
    cutoff = -DAY * (train_day or int(validation))
    def sql(query):
        return db.execute(query)

    def table(name, query):
        sql(f"CREATE TABLE {name} AS {query}")
        print(name, sql(f"SELECT count(*) FROM {name}").fetchone()[0],
              round(time.monotonic() - start, 1), "s", flush=True)

    sql("SET threads=4; SET memory_limit='3GB'; SET preserve_insertion_order=false")
    sql("CREATE VIEW events AS FROM 'data/history.parquet'")
    sql(f"""CREATE VIEW past AS SELECT user_id u, item_id i, event_type e,
            ({cutoff}-event_time_offset_us)//1000000 age,
            microcat_id m, region_id r, location_id l
            FROM events WHERE event_time_offset_us < {cutoff}""")
    if validation:
        # Historical inventory snapshots are unavailable. Use metadata observed by cutoff.
        table("inventory", """SELECT i, arg_min(m,age) m, arg_min(r,age) r,
              arg_min(l,age) l FROM past GROUP BY i""")
        table("anchors", """SELECT u,i a,max(-age) t FROM past
              WHERE age<=21600 AND e='view' GROUP BY u,i""")
        table("positive", f"""SELECT DISTINCT user_id u, item_id i FROM events
              WHERE event_time_offset_us >= {cutoff} AND event_time_offset_us < {cutoff+DAY}
              AND event_type='first_text_message'""")
        table("labels", """SELECT u,i,m,r FROM positive JOIN inventory USING(i)
              ANTI JOIN (SELECT u,i FROM past WHERE e='first_text_message') USING(u,i)""")
        table("queries", """SELECT u,a,m,r,l,-t anchor_age,list(DISTINCT b.i) truth
              FROM anchors JOIN inventory x ON a=x.i JOIN labels b USING(u,m,r)
              WHERE a<>b.i GROUP BY ALL""")
    else:
        sql("""CREATE VIEW inventory AS SELECT item_id i, microcat_id m,
              region_id r, location_id l FROM 'data/catalog.parquet'""")
        table("queries", """SELECT request_id,u,a,m,r,l,anchor_age FROM
              (SELECT request_id,user_id u,anchor_item_id a,-anchor_view_offset_us//1000000 anchor_age
              FROM 'data/requests_extra.parquet')
              JOIN inventory ON a=i""")

    table("groups_needed", "SELECT DISTINCT m,r FROM queries")
    table("pool", "SELECT * FROM inventory SEMI JOIN groups_needed USING(m,r)")
    table("personal", """SELECT u,i,m,r,bool_or(e='first_text_message') blocked,
          min(age) last_age, max(age) first_age, count(*) interactions, min(age) FILTER(e='favorite') fav
          FROM (SELECT u,i,e,age FROM past SEMI JOIN queries USING(u))
          JOIN pool USING(i) SEMI JOIN queries USING(u,m,r) GROUP BY ALL""")
    # Recent demand, with contacts and favorites weighted above views.
    table("demand", """SELECT i, sum((CASE e WHEN 'view' THEN 1 WHEN 'favorite'
          THEN 4 ELSE 12 END) * (CASE WHEN age<=21600 THEN 4 WHEN age<=86400
          THEN 2 ELSE 1 END))::INTEGER popularity,
          count(*) FILTER(e='first_text_message') contacts,
          count(*) FILTER(e='favorite') favorites,
          count(*) FILTER(e='view') view_count, min(age) fresh FROM past WHERE age<=259200
          GROUP BY i""")
    table("popular", """SELECT m,r,i,l,coalesce(popularity,0) p
          FROM pool LEFT JOIN demand USING(i)
          QUALIFY row_number() OVER(PARTITION BY m,r ORDER BY p DESC,i)<=150""")
    # Consecutive distinct views are directional evidence of substitution.
    table("pairs", """WITH transitions AS (
          SELECT i,lag(i) OVER w a,lag(age) OVER w - age gap
          FROM past WHERE age<=604800 AND e='view'
          WINDOW w AS (PARTITION BY u,m,r ORDER BY age DESC,i))
          SELECT a,i,count(*) n FROM transitions SEMI JOIN queries USING(a)
          WHERE a<>i AND gap BETWEEN 0 AND 1800 GROUP BY a,i""")
    table("neighbors", """SELECT a,i,m,r,l,n FROM pairs JOIN pool USING(i)
          QUALIFY row_number() OVER(PARTITION BY a ORDER BY n DESC,i)<=100""")
    if snapshot:
        return
    score_snapshot(db,validation,train_day,model,start)


def score_snapshot(db, validation, train_day, model, start):
    sql = db.execute
    if model:
        import lightgbm as lgb
        ranker = lgb.Booster(model_file=model)
    if validation:
        totals = [0., 0.]
        baseline = 0.
        count = 0
    else:
        sql("CREATE TABLE predictions(request_id VARCHAR, ids INTEGER[])")

    for batch in range(32):
        sql(f"CREATE OR REPLACE TEMP TABLE q AS FROM queries WHERE hash(u)%32={batch}")
        # Merge sources before ranking. Exclude all previously contacted items.
        sql("""CREATE OR REPLACE TEMP TABLE scored_items AS
            WITH candidates AS (
              SELECT u,a,i,0 n FROM q JOIN personal USING(u,m,r) WHERE NOT blocked
              UNION ALL SELECT u,a,i,n FROM q JOIN neighbors USING(a,m,r)
              UNION ALL SELECT u,a,i,0 FROM q JOIN popular USING(m,r)
            ), merged AS (
              SELECT u,a,i,max(n) n FROM candidates WHERE a<>i GROUP BY ALL
            ), scored AS (
              SELECT u,a,i, n, last_age, first_age, interactions, fav, popularity,
                contacts,favorites,view_count,fresh,(q.l=pool.l)::INT local_match,
                anchor_age,last_age-anchor_age delta,
                coalesce(3.0*exp(-last_age/43200.)+0.38*ln(interactions+1)
                    +coalesce(2.2*exp(-fav/259200.),0),0)
                + 0.85*ln(1+n) + 0.32*ln(1+coalesce(popularity,0))
                + 0.55*(q.l=pool.l)::INT score
              FROM merged JOIN q USING(u,a) JOIN pool USING(i)
              LEFT JOIN personal USING(u,i) LEFT JOIN demand USING(i)
              WHERE NOT coalesce(blocked,false)
            )
            SELECT *,row_number() OVER(PARTITION BY u,a ORDER BY score DESC,i) pos
            FROM scored QUALIFY pos<=100""")
        if train_day:
            # Export only features and anonymous group numbers for Colab.
            create = "CREATE OR REPLACE TABLE examples AS" if not batch else "INSERT INTO examples"
            sql(f"""{create} WITH labeled AS (
                SELECT s.*,list_contains(truth,i)::INT AS target FROM scored_items s
                JOIN q USING(u,a) QUALIFY max(target) OVER(PARTITION BY u,a)>0)
                SELECT {batch}*10000000::BIGINT+dense_rank() OVER(ORDER BY u,a) gid,
                * EXCLUDE(u,a,i) FROM labeled""")
            continue
        source, order = "scored_items", "pos"
        if model:
            import numpy as np
            names = ranker.feature_name()
            rows = sql("SELECT * FROM scored_items").fetchnumpy()
            features = np.column_stack([np.ma.asarray(rows[k],dtype=np.float32).filled(np.nan)
                                        for k in names])
            scores = ranker.predict(features, num_threads=4) if len(features) else np.empty(0)
            db.register("model_scores", {k:rows[k] for k in ("u","a","i","pos")} | {"prediction":scores})
            source, order = "model_scores", "prediction DESC,pos"
        extra = ",list(i ORDER BY pos) original" if validation else ""
        sql(f"""CREATE OR REPLACE TEMP TABLE ranked AS
            SELECT u,a,list(i ORDER BY {order}) ids {extra} FROM {source} GROUP BY u,a""")
        if model:
            db.unregister("model_scores")
            del rows, features, scores
        if validation:
            for ids, truth, original in sql("SELECT ids,truth,original FROM q LEFT JOIN ranked USING(u,a)").fetchall():
                baseline += evaluate(original or [], truth)[0]
                ndcg, recall = evaluate(ids or [], truth)
                totals[0] += ndcg
                totals[1] += recall
                count += 1
        else:
            sql("""INSERT INTO predictions SELECT request_id,coalesce(ids[:10],[])
                   FROM q LEFT JOIN ranked USING(u,a)""")
        if batch % 8 == 7:
            print("Batches", batch + 1, round(time.monotonic()-start, 1), flush=True)
    if train_day:
        sql(f"""COPY (FROM examples ORDER BY gid,pos) TO 'outputs/train{train_day}.parquet'
                (FORMAT PARQUET, COMPRESSION ZSTD)""")
        print(sql("SELECT count(*),count(distinct gid),sum(target) FROM examples").fetchone())
    elif validation:
        print("Baseline NDCG@10", baseline/count)
        print("Positive requests", count, "NDCG@10", totals[0]/count, "Recall@100", totals[1]/count)
    else:
        export(db, Path("outputs/trained") if model else Path("outputs"))


def export(db, directory):
    directory.mkdir(exist_ok=True)
    for suffix in ("", "_extra"):
        path = directory / f"answer{suffix}.csv"
        rows = db.execute(f"""SELECT request_id,ids FROM 'data/requests{suffix}.parquet'
            LEFT JOIN predictions USING(request_id) ORDER BY request_id""")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["request_id", "item_ids"])
            while batch := rows.fetchmany(5000):
                writer.writerows((key, " ".join(map(str, ids))) for key, ids in batch)
        print(path, path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--train-day", type=int, choices=range(2, 22))
    parser.add_argument("--model")
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="outputs") as tmp, duckdb.connect(str(Path(tmp) / "work.db")) as connection:
        run(connection, args.validate or bool(args.train_day), args.train_day, args.model)
