"""Build the primary buyer snapshot and encode day-zero candidates."""

import argparse
import hashlib
import zipfile
from pathlib import Path
from time import monotonic

import duckdb
import numpy as np

import audience
import channels
import scoring
import temporal_features
from fit_choice import support
from predict import snapshot
from temporal_codec import encode
from temporal_data import FORBIDDEN, ROOT

BLEND_HASH = "b5740012007a537a3c4c36a02aa78b3c378731c2e989a9a1bfd6d1efe6aba2b6"
CHOICE_HASH = "0d0e448a8dd745e1b50831824f7e4d3b04e67d8c99e5d0824a57ea5d4b12e67c"
CHOICE_PATH = Path("outputs/horizons/choice.npz")
PARTS = 24
PRIMARY_COUNT = 31_038
FEATURE_COUNT = 269
ANSWER_HASH = "f25974dc518e3014cd95bcac6dbf0330393107b64c415db567cc90ab53bc1a0d"


def verify_weights():
    path = ROOT / "temporal.zip"
    for artifact, expected in [(path, BLEND_HASH), (CHOICE_PATH, CHOICE_HASH)]:
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unverified weights in {artifact}")
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if archive.read(name) != (ROOT / "models" / name).read_bytes():
                raise ValueError(f"Unexpected weights {name}")
    with np.load(ROOT / "models/encoding.npz", allow_pickle=False) as enc:
        names = enc["features"].tolist()
        cuts = enc["cuts"]
    if (
        len(names) != FEATURE_COUNT
        or len(set(names)) != FEATURE_COUNT
        or (
            FORBIDDEN | {"g", "n", "target", "viewed", "liked_next", "elapsed"}
        ).intersection(names)
    ):
        raise ValueError("Invalid input schema")
    return names, cuts


def encode_rows(rows, names, cuts):
    n = len(rows["i"])
    if n == 0:
        raise ValueError("No candidates")
    g = rows["g"]
    if np.any((g[1:] == g[:-1]) & (rows["i"][1:] <= rows["i"][:-1])):
        raise ValueError("Candidates must be unique and ordered by listing")
    # Only the 32 context items are pooled. Every eligible candidate gets a score.
    mask = support(rows, g)
    known = ~np.ma.getmaskarray(rows["last_age"])
    codes = np.empty((n, len(names)), np.uint8)
    for start in range(0, n, 65536):
        sl = slice(start, start + 65536)
        data = scoring.matrix({k: rows[k][sl] for k in names}, names)
        codes[sl] = encode(data, cuts)
    if not np.array_equal(codes[:, names.index("last_age")] != 0, known):
        raise ValueError("Inconsistent familiarity mask")
    return {"g": g, "i": rows["i"], "codes": codes, "mask": mask, "known": known}


def build_batch(db, part, names, cuts):
    source = channels.build_batch(db, 0, part, PARTS, partitioned=False)
    enriched = audience.enrich(
        f"SELECT * EXCLUDE(is_anchor) FROM ({source}) WHERE is_anchor=0"
    )
    temporal_features.prepare_scope(db, enriched, False)
    temporal_features.graph_batch(db, part, PARTS)
    cols = ",".join(f'"{name}"::FLOAT AS "{name}"' for name in names)
    rows = db.execute(f"""SELECT g,i,{cols}
        FROM ({temporal_features.expand()}) ORDER BY g,i""").fetchnumpy()
    n, groups = db.execute("SELECT count(*),count(distinct g) FROM scope").fetchone()
    if (
        len(rows["i"]) != n
        or len(np.unique(rows["g"])) != groups
        or groups != db.execute("SELECT count(*) FROM qc").fetchone()[0]
    ):
        raise ValueError("Unexpected group count")
    return encode_rows(rows, names, cuts)


def prepare(folder):
    names, cuts = verify_weights()
    start = monotonic()
    folder.mkdir(parents=True, exist_ok=False)
    with duckdb.connect(str(folder / "snapshot.db")) as db:
        db.execute("SET enable_progress_bar=false")
        snapshot(db, False, variant="contextual")
        print("Snapshot", round(monotonic() - start), flush=True)
        n = db.execute(
            "SELECT count(*),count(distinct request_id),count(distinct g) FROM requests"
        ).fetchone()
        if n != (PRIMARY_COUNT,) * 3:
            raise ValueError("Unexpected primary requests")
        db.execute(
            "COPY (SELECT request_id,g FROM requests ORDER BY request_id) TO ? (FORMAT PARQUET)",
            [str(folder / "requests.parquet")],
        )
        db.execute("SET threads=1")
        temporal_features.setup(db)
        db.execute("SET threads=4")
        print("Feature tables", round(monotonic() - start), flush=True)
        for part in range(PARTS):
            block = build_batch(db, part, names, cuts)
            tmp = folder / f"part{part}.partial.npz"
            np.savez(tmp, **block)
            tmp.replace(folder / f"part{part}.npz")
            print(
                "Features",
                part,
                len(block["g"]),
                round(monotonic() - start),
                flush=True,
            )
            del block


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out)
