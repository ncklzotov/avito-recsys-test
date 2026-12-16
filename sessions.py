"""Short-lived buyer interests via two-hop links to other browsing sessions."""

import argparse
from time import monotonic

import numpy as np
from scipy.sparse import csr_matrix

from retrieve import connect


def build(db):
    start = monotonic()
    db.execute("CREATE OR REPLACE TABLE sessions(g INT,i INT,near FLOAT,leads FLOAT)")
    for shard in range(32):
        x = db.execute(f"""SELECT u,m,r,i,age,action,clicks,coalesce(g,0) g,
                  age//21600 bucket FROM edges LEFT JOIN intent USING(u,m,r)
                  WHERE shard={shard} ORDER BY m,r,u,bucket,age,i""").fetchnumpy()
        if not len(x["u"]):
            continue
        data = links(x)
        for part in data:
            db.register("part", part)
            db.execute("INSERT INTO sessions FROM part")
            db.unregister("part")
        if shard % 8 == 7:
            print("Sessions", shard + 1, round(monotonic() - start), flush=True)


def links(x):
    # Keep mutable item metadata within its own event group.
    new_group = (np.diff(x["m"]) != 0) | (np.diff(x["r"]) != 0)
    user_start = np.r_[True, new_group | (np.diff(x["u"]) != 0)]
    session_start = user_start | np.r_[True, np.diff(x["bucket"]) != 0]
    profile = user_start.cumsum(dtype=np.int32) - 1
    event = session_start.cumsum(dtype=np.int32) - 1
    owner = profile[session_start]
    groups = x["g"][user_start]
    query = np.flatnonzero(groups)
    if not len(query):
        return
    group_id = np.r_[0, new_group.cumsum()]
    key = (group_id << 32) + x["i"].astype(np.int64)
    first, idx = np.unique(key, return_index=True, return_inverse=True)[1:]
    items = x["i"][first]
    idx = idx.astype(np.int32)
    freq = np.bincount(idx)
    degree = np.bincount(event)
    recent = x["age"][user_start][profile]
    elapsed = x["age"] - recent
    # Exponential decay relative to the buyer's most recent action in the group.
    importance = 1 + 0.2 * np.log1p(x["clicks"]) + 0.22 * (x["action"] - 1)
    w = importance * np.exp(-elapsed / 7200.0) / (freq[idx] + 6) ** 0.5
    w[elapsed > 43200] = 0
    seeds = csr_matrix((w.astype("f"), (profile, idx)))[query]
    seeds.eliminate_zeros()
    z = np.exp(-x["age"] / 240000.0) / np.sqrt(3 + degree[event])
    matching = csr_matrix((z.astype("f"), (idx, event)))
    evidence = importance * np.exp(-x["age"] / 156000.0) / (degree[event] + 4) ** 0.28
    targets = csr_matrix((evidence.astype("f"), (event, idx)))
    conversion = csr_matrix(((evidence * (x["action"] == 3)).astype("f"), (event, idx)))
    conversion.eliminate_zeros()
    for offset in range(0, len(query), 384):
        selected = query[offset : offset + 384]
        sim = (seeds[offset : offset + 384] @ matching).tocsr()
        rows = np.repeat(selected, np.diff(sim.indptr))
        sim.data[owner[sim.indices] == rows] = 0
        sim.eliminate_zeros()
        sim.data **= 1.35
        for j in np.flatnonzero(np.diff(sim.indptr) > 240):
            part = sim.data[sim.indptr[j] : sim.indptr[j + 1]]
            part[np.argpartition(part, -240)[:-240]] = 0
        sim.eliminate_zeros()
        scores = (sim @ targets).tocsr()
        scores.eliminate_zeros()
        if not scores.nnz:
            continue
        scores.sort_indices()
        values = scores.data / (freq[scores.indices] + 3) ** 0.33
        keep = np.ones(len(values), bool)
        for j in np.flatnonzero(np.diff(scores.indptr) > 180):
            sl = slice(scores.indptr[j], scores.indptr[j + 1])
            keep[sl][np.argpartition(values[sl], -180)[:-180]] = False
        rid = np.repeat(np.arange(len(selected)), np.diff(scores.indptr))[keep]
        cid = scores.indices[keep]
        yield {
            "g": groups[selected[rid]],
            "i": items[cid],
            "near": values[keep],
            "leads": np.asarray((sim @ conversion)[rid, cid]).ravel(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("day", type=int)
    with connect(parser.parse_args().day) as db:
        build(db)
