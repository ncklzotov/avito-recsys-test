"""Score frozen day-zero features and independently verify the contextual ranking."""

import argparse
import hashlib
from pathlib import Path
from time import monotonic

import duckdb
import numpy as np

from check import check
from choice_rank import load_choice, predict_choice
from horizon_labels import OUT
from predict import write_answer
from serve_contextual import (
    ANSWER_HASH,
    FEATURE_COUNT,
    PARTS,
    PRIMARY_COUNT,
    ROOT,
    encode_rows,
    prepare,
    verify_weights,
)
from temporal_rank import Models, blend_components, neural


def predict(block, models, params):
    g, i, codes = block["g"], block["i"], block["codes"]
    if codes.shape != (len(g), FEATURE_COUNT) or codes.dtype != np.uint8 or not len(g):
        raise ValueError("Invalid feature block")
    if np.any(g[1:] < g[:-1]) or np.any((g[1:] == g[:-1]) & (i[1:] <= i[:-1])):
        raise ValueError("Invalid candidate order")
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    sizes = np.diff(np.r_[starts, len(g)])
    np.testing.assert_array_equal(
        np.add.reduceat(block["mask"].astype(int), starts), np.minimum(32, sizes)
    )
    np.testing.assert_array_equal(
        block["known"], codes[:, models.names.index("last_age")] != 0
    )
    chunks = []
    for a in range(0, len(g), 32768):
        sl = slice(a, a + 32768)
        x = {"known": block["known"][sl]}
        for name in ("links", "deep", "activity", "conversion", "unseen"):
            x[name] = models.trees[name].inplace_predict(
                codes[sl], missing=0, predict_type="margin"
            )
        for name in ("net4", "net10"):
            x[name] = neural(codes[sl], models.networks[name])[:, 0]
        chunks.append(blend_components(x)["blend"])
    base = np.concatenate(chunks)
    choice = predict_choice(codes, g, block["mask"], params)
    if not np.isfinite(base + choice).all():
        raise ValueError("Nonfinite margin")
    return {"g": g, "i": i, "blend": base, "choice": choice}


def score(db, folder):
    inputs = [folder / f"part{part}.npz" for part in range(PARTS)]
    for path in [folder / "requests.parquet", *inputs]:
        if not path.is_file():
            raise FileNotFoundError(path)
    verify_weights()
    models = Models(ROOT / "models")
    params = load_choice()
    scores = folder / "scores"
    scores.mkdir(exist_ok=False)
    start = monotonic()
    for part, path in enumerate(inputs):
        with np.load(path, allow_pickle=False) as archive:
            block = dict(archive)
        result = predict(block, models, params)
        db.register("margins", result)
        tmp = scores / f"part{part}.partial"
        db.execute("COPY margins TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(tmp)])
        db.unregister("margins")
        tmp.replace(tmp.with_suffix(".parquet"))
        print("Scored", part, len(result["g"]), round(monotonic() - start), flush=True)
        del block, result


def independent_lists(rows):
    g, i = rows["g"], rows["i"]
    s = (rows["blend"] + rows["choice"]) * 0.5
    if not np.isfinite(s).all():
        raise ValueError("Invalid score")
    order = np.lexsort((i, -s, g))
    starts = np.flatnonzero(np.r_[True, np.diff(g[order]) != 0])
    ends = np.minimum(starts + 10, np.r_[starts[1:], len(order)])
    return {
        int(g[order[a]]): " ".join(map(str, i[order[a:b]]))
        for a, b in zip(starts, ends, strict=True)
    }


def check_replay(db):
    """Compare the serving path with the saved historical evaluation on D1."""
    names, cuts = verify_weights()
    cols = ",".join(f'"{name}"' for name in names)
    rows = db.execute(f"""SELECT g,i,{cols}
        FROM '{ROOT}/eval1/0.parquet' ORDER BY g,i""").fetchnumpy()
    block = encode_rows(rows, names, cuts)
    del rows
    with np.load(OUT / "codes1/0.npz", allow_pickle=False) as archive:
        for key in ("g", "i", "codes"):
            np.testing.assert_array_equal(archive[key], block[key])
    got = predict(block, Models(ROOT / "models"), load_choice())
    old = db.execute(f"""SELECT s.*, c.choice FROM '{ROOT}/scores1/0.parquet' s
        JOIN '{OUT}/choice1/0.parquet' c USING(g,i) ORDER BY g,i""").fetchnumpy()
    old["blend"] = blend_components(old)["blend"]
    for key in ("g", "i"):
        np.testing.assert_array_equal(got[key], old[key])
    for key in ("blend", "choice"):
        np.testing.assert_allclose(got[key], old[key], atol=1e-5, rtol=0)
        print(key, "max error", abs(got[key] - old[key]).max())
    lists = independent_lists(got)
    if lists != independent_lists(old):
        raise ValueError("Historical ranking mismatch")
    print("Historical replay passed", len(lists), "requests", len(got["i"]), "pairs")


def export(db, folder, verify_only=False):
    files = [str(folder / "scores" / f"part{k}.parquet") for k in range(PARTS)]
    expected = {}
    n = 0
    for part, file in enumerate(files):
        rows = db.execute(
            "SELECT * FROM read_parquet(?) ORDER BY g,i", [file]
        ).fetchnumpy()
        with np.load(folder / f"part{part}.npz", allow_pickle=False) as z:
            for key in ("g", "i"):
                np.testing.assert_array_equal(z[key], rows[key])
        groups = independent_lists(rows)
        if expected.keys() & groups.keys():
            raise ValueError("Group split across partitions")
        expected.update(groups)
        n += len(rows["g"])
    db.execute(
        "CREATE TEMP TABLE requests AS FROM read_parquet(?)",
        [str(folder / "requests.parquet")],
    )
    ids = db.execute("SELECT request_id,g FROM requests ORDER BY request_id").fetchall()
    if (
        len(ids) != PRIMARY_COUNT
        or len({r for r, g in ids}) != len(ids)
        or set(expected) != {g for r, g in ids}
    ):
        raise ValueError("Invalid query coverage")
    raw = (
        "request_id,item_ids\n" + "".join(f"{r},{expected[g]}\n" for r, g in ids)
    ).encode()
    path = folder / "answer.csv"
    if hashlib.sha256(raw).hexdigest() != ANSWER_HASH:
        raise ValueError("Ranking differs from the accepted contextual answer")
    if not verify_only:
        if path.exists():
            raise FileExistsError(path)
        db.execute(
            """CREATE TEMP TABLE ranked AS
           SELECT g,list(i ORDER BY (blend+choice) DESC,i)[:10] ids
           FROM read_parquet(?) GROUP BY g""",
            [files],
        )
        tmp = folder / "answer.tmp"
        write_answer(db, tmp)
        if tmp.read_bytes() != raw:
            raise ValueError("SQL and independent ranking disagree")
        tmp.replace(path)
    if path.read_bytes() != raw or not (0 < len(raw) <= 5_000_000):
        raise ValueError("Invalid CSV")
    print(
        "Verified",
        n,
        "pairs",
        len(ids),
        "requests",
        len(raw),
        "bytes",
        hashlib.sha256(raw).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/contextual"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Start from the source Parquets in an unused directory",
    )
    mode.add_argument(
        "--verify", action="store_true", help="Check cached scores and the primary CSV"
    )
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        prepare(args.out)
    with duckdb.connect() as db:
        db.execute(
            "SET threads=2; SET memory_limit='2GB'; SET enable_progress_bar=false"
        )
        if args.replay:
            check_replay(db)
        else:
            if not args.verify:
                score(db, args.out)
            export(db, args.out, args.verify)
            check(db, main_only=args.out)
