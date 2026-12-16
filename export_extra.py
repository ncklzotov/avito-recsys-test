"""Reuse Discovery for extra requests outside the contextual inference budget."""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from check import check
from serve_contextual import ANSWER_HASH

DISCOVERY_HASH = "f646ee0728fc5c3a73bceb1e531b835b3617276e58b7af71ccce3192c9eb3e3b"
HEADER = ["request_id", "item_ids"]


def merge(primary, discovery, output):
    """Preserve the extended file's order and replace only primary rankings."""
    rows = csv.reader(primary)
    extended = csv.reader(discovery)
    if next(rows, None) != HEADER or next(extended, None) != HEADER:
        raise ValueError("Invalid prediction header")
    replacements = dict(rows)
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(HEADER)
    total = matched = 0
    for request, items in extended:
        if request in replacements:
            items = replacements.pop(request)
            matched += 1
        writer.writerow((request, items))
        total += 1
    if replacements:
        raise ValueError("Missing primary requests in the extended set")
    return matched, total - matched


def build(primary, discovery, out):
    for path, digest in [(primary, ANSWER_HASH), (discovery, DISCOVERY_HASH)]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected predictions in {path}")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        main = folder / "answer.csv"
        extra = folder / "answer_extra.csv"
        main.write_bytes(primary.read_bytes())
        with (
            main.open(encoding="utf-8", newline="") as a,
            discovery.open(encoding="utf-8", newline="") as b,
            extra.open("w", encoding="utf-8", newline="") as result,
        ):
            matched, other = merge(a, b, result)
        print(f"Contextual: {matched}, Discovery: {other}", flush=True)
        with duckdb.connect() as db:
            db.execute("SET enable_progress_bar=false")
            check(db, folder=folder)
        out.mkdir()
        main.rename(out / main.name)
        extra.rename(out / extra.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary", type=Path, default=Path("outputs/contextual/answer.csv")
    )
    parser.add_argument(
        "--discovery", type=Path, default=Path("outputs/discovery/answer_extra.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/contextual_mixed"))
    args = parser.parse_args()
    build(args.primary, args.discovery, args.out)
