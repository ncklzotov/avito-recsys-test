"""Recover message-time targets only. Keep the buyer and listing keys on disk locally."""

import hashlib
from pathlib import Path

import duckdb
import numpy as np

from solve import DAY
from temporal_data import ROOT, TRAIN_DAYS

OUT = Path("outputs/horizons")
HOUR = DAY // 24


def bins(elapsed):
    t = np.asarray(elapsed)
    if np.any((t < 0) | (t >= DAY)):
        raise ValueError("Outside forecast interval")
    return np.searchsorted([HOUR // 2, 6 * HOUR], t, side="right").astype(np.uint8)


def prepare():
    OUT.mkdir(exist_ok=True)
    with duckdb.connect() as db:
        sql = db.execute
        sql("SET threads=4; SET memory_limit='2GB'; SET enable_progress_bar=false")
        sql(f"""CREATE TEMP TABLE msg AS WITH p AS (
          SELECT user_id u,item_id i,((-event_time_offset_us-1)//{DAY}+1)::INT d,
                 event_time_offset_us t FROM 'data/history.parquet'
          WHERE event_type='first_text_message' AND event_time_offset_us>=-{10 * DAY}
              AND event_time_offset_us<0)
          SELECT d,u,i,min(t+d*{DAY}) elapsed FROM p GROUP BY d,u,i""")
        print("messages", sql("SELECT count(*) FROM msg").fetchone(), flush=True)
        times = []
        digest = hashlib.sha256()
        for day in (*TRAIN_DAYS, 3, 2, 1):
            sql(f"ATTACH 'outputs/snap{day}.db' AS v (READ_ONLY)")
            sql(f"""CREATE OR REPLACE TEMP TABLE truth_time AS
              WITH t AS (SELECT g,u,unnest(truth) i FROM v.requests SEMI JOIN v.contexts USING(u,g,a))
              SELECT g,i,elapsed FROM t LEFT JOIN (FROM msg WHERE d={day}) p USING(u,i)""")
            n, ok, k = sql(
                "SELECT count(*),count(elapsed),count(distinct (g,i)) FROM truth_time"
            ).fetchone()
            if n != ok or n != k:
                raise ValueError("Invalid truth")
            sql(f"COPY truth_time TO '{OUT}/truth{day}.parquet' (FORMAT PARQUET)")
            sql("DETACH v")
            if day not in TRAIN_DAYS:
                print("Local only", day, n, flush=True)
                continue
            # The training export preserved every positive and sorted each part
            # by g,i. Restore their order and verify multiple independent columns.
            start = len(times)
            for part in range(8):
                raw = sql(f"""SELECT g,i,last_age,fresh,anchor_age,elapsed
                    FROM 'outputs/visits{day}_{part}.parquet' LEFT JOIN truth_time USING(g,i)
                    WHERE target=1 ORDER BY g,i""").fetchnumpy()
                cached = sql(f"""SELECT g,last_age,fresh,anchor_age,sample_weight FROM
                    read_parquet('{ROOT}/fit{day}/{part}.parquet',file_row_number=true)
                    WHERE target=1 ORDER BY file_row_number""").fetchnumpy()
                for key in ["g", "last_age", "fresh", "anchor_age"]:
                    np.testing.assert_array_equal(
                        np.ma.filled(raw[key].astype(np.float32), np.nan),
                        np.ma.filled(cached[key].astype(np.float32), np.nan),
                    )
                if (
                    np.ma.count_masked(raw["elapsed"])
                    or (cached["sample_weight"] != 1).any()
                    or len(np.unique(np.stack([raw["g"], raw["i"]], axis=1), axis=0))
                    != len(raw["g"])
                ):
                    raise ValueError("Mismatched positives")
                digest.update(np.asarray(cached["g"], dtype="<i4").tobytes())
                times.append(bins(raw["elapsed"]))
            print(day, n, np.bincount(np.concatenate(times[start:])), flush=True)
        values = np.concatenate(times)
        if len(values) != 51570 or np.max(values) > 2:
            raise ValueError("Unexpected target population")
        dest = OUT / "bins.npy"
        np.save(dest, values, allow_pickle=False)
        np.testing.assert_array_equal(np.load(dest, allow_pickle=False), values)
        print(
            "Only positive bins",
            np.bincount(values),
            "groups digest",
            digest.hexdigest(),
        )
        print(dest, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    prepare()
