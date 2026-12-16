"""Prepare chronological folds. Only training features leave this workspace."""

import argparse
from pathlib import Path
from time import monotonic

import duckdb

import audience
import scoring
import temporal_features as temporal
from solve import DAY

ROOT = Path("outputs/temporal")
TRAIN_DAYS = tuple(range(4, 11))
LOCAL_DAYS = (1, 2, 3)
FORBIDDEN = {
    "user_id",
    "item_id",
    "u",
    "i",
    "a",
    "m",
    "l",
    "r",
    "gid",
    "request_id",
    "truth",
    "is_anchor",
}


def batch_source(day, part):
    if day == 1:
        return audience.enrich(
            f"SELECT * EXCLUDE(is_anchor) FROM 'outputs/wide1/{part}.parquet' WHERE is_anchor=0"
        )
    return f"FROM 'outputs/visits{day}_{part}.parquet'"


def prepare(db, day):
    db.execute("""CREATE TEMP TABLE examples AS SELECT g,gid,u,len(truth) n,truth
        FROM requests SEMI JOIN contexts USING(g,u,a)""")
    if day in TRAIN_DAYS:
        # Future events can provide supervised targets only. The feature builders
        # only read the historical views. All three horizons end before day 3.
        db.execute(f"""CREATE TEMP TABLE outcomes AS
            SELECT user_id u,item_id i,bool_or(event_type='view')::INT viewed,
                bool_or(event_type='favorite')::INT liked_next
            FROM events SEMI JOIN examples ON u=user_id
            WHERE event_time_offset_us >= {-day * DAY} AND event_time_offset_us < {(-day + 1) * DAY}
            GROUP BY user_id,item_id""")
    else:
        db.execute(f"""COPY (SELECT * FROM examples ORDER BY g)
            TO '{ROOT}/queries{day}.parquet' (FORMAT PARQUET)""")
    temporal.setup(db)


def projection(db, base):
    names = [c[0] for c in db.execute(temporal.expand() + " LIMIT 0").description]
    extra = names[names.index("voters") :]
    features = base + extra
    if (
        len(features) != 269
        or len(set(features)) != len(features)
        or not set(features) <= set(names)
    ):
        raise ValueError("Unexpected feature schema")
    if set(features) & (
        FORBIDDEN | {"target", "g", "sample_weight", "viewed", "liked_next", "n"}
    ):
        raise ValueError("Unexpected identifier or label feature")
    return ",".join(f'x."{key}"::FLOAT AS "{key}"' for key in features)


def build(day):
    train = day in TRAIN_DAYS
    if not train and day not in LOCAL_DAYS:
        raise ValueError(day)
    ROOT.mkdir(exist_ok=True)
    tag = "fit" if train else "eval"
    folder = ROOT / f"{tag}{day}"
    folder.mkdir(exist_ok=True)
    if all((folder / f"{p}.parquet").is_file() for p in range(8)):
        return
    base = scoring.booster("outputs/frozen/retained_models/point.ubj").feature_names
    start = monotonic()
    with duckdb.connect(f"outputs/snap{day}.db", read_only=True) as db:
        db.execute(
            "SET threads=4; SET memory_limit='3GB'; SET enable_progress_bar=false"
        )
        prepare(db, day)
        print(day, "features ready", round(monotonic() - start), flush=True)
        for part in range(8):
            final = folder / f"{part}.parquet"
            if final.is_file():
                continue
            temporal.prepare_scope(db, batch_source(day, part), train)
            temporal.graph_batch(db, part, 8)
            names = projection(db, base)
            # Original keys stay in local eval shards only.
            labels = (
                """x.sample_weight,coalesce(o.viewed,0) viewed,
                   coalesce(o.liked_next,0) liked_next"""
                if train
                else "x.i"
            )
            join = "LEFT JOIN outcomes o ON o.u=e.u AND o.i=x.i" if train else ""
            tmp = final.with_suffix(".partial")
            db.execute(f"""COPY (SELECT x.g,x.target,e.n,{labels},{names}
                FROM ({temporal.expand()}) x JOIN examples e USING(g) {join}
                WHERE IF(list_contains(e.truth,x.i)=(x.target=1),true,error('Target mismatch'))
                ORDER BY x.g,x.i) TO '{tmp.as_posix()}'
                (FORMAT PARQUET,COMPRESSION ZSTD,COMPRESSION_LEVEL 4)""")
            tmp.replace(final)
            print(
                day, part, round(monotonic() - start), final.stat().st_size, flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="+", choices=range(1, 11))
    for day in parser.parse_args().days:
        build(day)
