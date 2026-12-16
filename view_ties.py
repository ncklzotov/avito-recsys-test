"""Preserve historical last-view tie breaks without storing any identifiers.

Only needed for exact replay of the original discovery run. Both choices
are completed gaps between historical events. New runs use the longer gap.
"""

import hashlib
from pathlib import Path

import duckdb
import numpy as np


def fingerprint(rows):
    # Reject applying a positional mask to another cutoff or request set.
    h = hashlib.sha256()
    for name in ("u", "i", "hi", "lo"):
        h.update(np.asarray(rows[name], dtype="<i8").tobytes())
    return h.digest()


def save(rows, path):
    short = rows["original"] == rows["lo"]
    if not np.all(short | (rows["original"] == rows["hi"])):
        raise ValueError("Historical gap is outside the tied choices")
    payload = fingerprint(rows) + np.packbits(short).tobytes()
    with path.open("xb") as file:
        file.write(hashlib.sha256(payload).digest() + payload)


def restore(db, path):
    rows = db.execute("""SELECT u,i,last_gap hi,short_gap lo FROM seen
        WHERE last_gap<>short_gap ORDER BY u,i""").fetchnumpy()
    data = path.read_bytes()
    n = len(rows["u"])
    if (
        len(data) != 64 + (n + 7) // 8
        or data[:32] != hashlib.sha256(data[32:]).digest()
        or data[32:64] != fingerprint(rows)
    ):
        raise ValueError("Invalid view tie file or incompatible historical inputs")
    short = np.unpackbits(np.frombuffer(data[64:], np.uint8), count=n).astype(bool)
    db.register("short_views", {key: rows[key][short] for key in ("u", "i")})
    try:
        db.execute("""UPDATE seen SET last_gap=short_gap FROM short_views v
            WHERE v.u=seen.u AND v.i=seen.i""")
    finally:
        db.unregister("short_views")


def extract(db, path):
    """One-time migration from the original pre-cutoff feature snapshot."""
    rows = db.execute("""WITH users AS (
        SELECT DISTINCT u FROM requests SEMI JOIN 'data/requests.parquet' USING(request_id)
        ), stream AS (
        SELECT u,i,e,age,age-lead(age) OVER (PARTITION BY u ORDER BY age DESC,i,e) gap
        FROM past SEMI JOIN users USING(u) WHERE age<=604800
        ), ties AS (
        SELECT u,i,arg_min(gap,age ORDER BY gap DESC) FILTER(e='view') hi,
                   arg_min(gap,age ORDER BY gap ASC) FILTER(e='view') lo
        FROM stream GROUP BY u,i HAVING hi<>lo)
        SELECT u,i,hi,lo,last_gap AS original
        FROM ties JOIN behavior USING(u,i) ORDER BY u,i""").fetchnumpy()
    save(rows, path)


if __name__ == "__main__":
    with duckdb.connect("outputs/snap0.db", read_only=True) as db:
        db.execute("SET threads=4")
        extract(db, Path("outputs/view_ties.bin"))
