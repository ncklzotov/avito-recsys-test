"""Materialize a time snapshot and sparse collaborative retrieval lists."""

import argparse
import time
from pathlib import Path

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from solve import run


def connect(day):
    db = duckdb.connect(f"outputs/snap{day}.db")
    db.execute(
        "SET threads=4; SET memory_limit='3GB'; SET preserve_insertion_order=false; SET enable_progress_bar=false"
    )
    return db


def graph(db):
    # Compound keys prevent cross-region and cross-category paths.
    sql = db.execute
    sql("""CREATE OR REPLACE TABLE intent AS SELECT u,m,r,
        row_number() OVER(ORDER BY u,m,r)::INT g FROM (SELECT DISTINCT u,m,r FROM queries)""")
    sql("""CREATE OR REPLACE TABLE edges AS
        SELECT u,m,r,i,min(age)::INT age, max(CASE e WHEN 'view' THEN 1
          WHEN 'favorite' THEN 2 ELSE 3 END)::INT AS action, count(*)::INT clicks,
          (hash(m,r)%32)::INT shard
        FROM past SEMI JOIN groups_needed USING(m,r)
        WHERE age<=864000 GROUP BY u,m,r,i ORDER BY shard""")
    sql("""CREATE OR REPLACE TABLE paths(g INT,i INT, affinity FLOAT,
        support FLOAT, peer_contact FLOAT)""")
    print("Graph edges", sql("SELECT count(*) FROM edges").fetchone()[0], flush=True)
    for shard in range(32):
        x = sql(f"""SELECT u,m,r,i,age,action,clicks,coalesce(g,0) g
                  FROM edges LEFT JOIN intent USING(u,m,r) WHERE shard={shard}
                  ORDER BY u,m,r,i""").fetchnumpy()
        if not len(x["u"]):
            continue
        boundary = np.r_[
            True,
            (np.diff(x["u"]) != 0) | (np.diff(x["m"]) != 0) | (np.diff(x["r"]) != 0),
        ]
        row = np.cumsum(boundary, dtype=np.int32) - 1
        items, col = np.unique(x["i"], return_inverse=True)
        col = col.astype(np.int32)
        groups = x["g"][boundary]
        active = np.flatnonzero(groups)
        if not len(active):
            continue
        degree = np.bincount(row)
        freq = np.bincount(col)
        decay = np.exp(-x["age"] / 432000.0)
        strength = (
            1 + 0.35 * (x["action"] - 1) + 0.18 * np.log(np.minimum(8, x["clicks"]))
        )

        shape = (len(groups), len(items))

        def matrix(values, row=row, col=col, shape=shape):
            return csr_matrix((np.asarray(values, np.float32), (row, col)), shape=shape)

        # Downweight ubiquitous seeds and prolific browsers, exclude the buyer.
        seed = matrix(strength * np.exp(-x["age"] / 86400.0) / (freq[col] + 4) ** 0.55)[
            active
        ]
        peers = matrix(strength * decay / (degree[row] + 4) ** 0.42).T.tocsr()
        weights = decay * strength / (degree[row] + 4) ** 0.25
        candidates = matrix(weights)
        contacts = matrix(weights * (x["action"] == 3))
        contacts.eliminate_zeros()
        for start in range(0, len(active), 256):
            selected = active[start : start + 256]
            sim = (seed[start : start + 256] @ peers).tocsr()
            rr = np.repeat(np.arange(len(selected)), np.diff(sim.indptr))
            sim.data[sim.indices == selected[rr]] = 0
            sim.data **= 1.65
            sim.eliminate_zeros()
            for j in np.flatnonzero(np.diff(sim.indptr) > 180):
                part = sim.data[sim.indptr[j] : sim.indptr[j + 1]]
                part[np.argpartition(part, -180)[:-180]] = 0
            sim.eliminate_zeros()
            scores = (sim @ candidates).tocsr()
            scores.sort_indices()
            if not scores.nnz:
                continue
            popularity = freq[scores.indices]
            balanced = scores.data / (2 + popularity) ** 0.28
            keep = np.ones(scores.nnz, dtype=bool)
            for j in np.flatnonzero(np.diff(scores.indptr) > 160):
                sl = slice(scores.indptr[j], scores.indptr[j + 1])
                keep[sl][np.argpartition(balanced[sl], -160)[:-160]] = False
            rid = np.repeat(np.arange(len(selected)), np.diff(scores.indptr))[keep]
            cid = scores.indices[keep]
            pc = np.asarray((sim @ contacts)[rid, cid]).ravel()
            db.register(
                "part",
                {
                    "g": groups[selected[rid]],
                    "i": items[cid],
                    "affinity": balanced[keep],
                    "support": scores.data[keep],
                    "peer_contact": pc,
                },
            )
            sql("INSERT INTO paths FROM part")
            db.unregister("part")
        if shard % 8 == 7:
            print("Shards", shard + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", type=int, choices=range(20))
    parser.add_argument(
        "--reuse", action="store_true", help="Use an already prepared snapshot"
    )
    args = parser.parse_args()
    Path("outputs").mkdir(exist_ok=True)
    start = time.monotonic()
    with connect(args.day) as db:
        if not args.reuse:
            run(db, bool(args.day), args.day, snapshot=True)
        graph(db)
    print("Seconds", round(time.monotonic() - start))
