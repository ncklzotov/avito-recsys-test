"""Rebuild primary recommendations from source Parquet and frozen model weights."""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import duckdb
import lightgbm as lgb
import numpy as np

import audience
import behavior
import channels
import market
import proximity
import retrieve
import scoring
import sessions
import shortlist
from check import check
from metrics import evaluate
from solve import run


def snapshot(db, validation=False, *, variant="direct", ties=None):
    run(db, validation, snapshot=True)
    # Keep the complete market universe for cohort statistics. Only the
    # primary buyers need personalized lists. Requests are split by buyer.
    if not validation:
        db.execute("""CREATE TEMP TABLE queries AS
            FROM main.queries SEMI JOIN 'data/requests.parquet' USING(request_id)""")
        db.execute("""CREATE TEMP TABLE personal AS
            FROM main.personal SEMI JOIN queries USING(u,m,r)""")
    retrieve.graph(db)
    shortlist.prepare(db)
    behavior.prepare(db, ties)
    sessions.build(db)
    channels.prepare(db, int(validation))
    # Stabilize floating-point reductions before applying tree thresholds.
    db.execute("SET threads=1")
    db.execute("""CREATE TEMP TABLE edges AS FROM main.edges ORDER BY i,u,m,r""")
    db.execute("""CREATE OR REPLACE TEMP TABLE personal AS
        FROM main.personal SEMI JOIN queries USING(u,m,r) ORDER BY u,m,r,i""")
    audience.prepare(db)
    if variant in ("direct", "hybrid"):
        market.prepare(db)
    db.execute("SET threads=4")


def select_candidates(db, batch, batches, selectors, validation=False, visitor=None):
    if visitor is not None:
        proximity.build(db, batch, batches)
        db.execute(
            "CREATE OR REPLACE TEMP TABLE extra_items AS SELECT g,i FROM proximity"
        )
    # Even on validation, day=0 keeps targets out of both scoring branches.
    query = channels.build_batch(
        db, 0, batch, batches, partitioned=False, extra=visitor is not None
    )
    db.execute(f"""CREATE OR REPLACE TEMP TABLE features AS SELECT * FROM ({query})
        WHERE is_anchor=0""")
    scores = scoring.predict(db, "FROM features", selectors)
    db.register("pool_scores", scores)
    if visitor is None:
        db.execute("""CREATE OR REPLACE TEMP TABLE chosen AS SELECT *,point selection FROM pool_scores
            QUALIFY row_number() OVER(PARTITION BY g ORDER BY selection DESC,i)<=128""")
    else:
        augmented = audience.enrich("FROM features")
        extra = scoring.predict(db, augmented, [visitor])
        db.register("audience_scores", extra)
        # Keep the original margins intact. The vote adjustment only controls
        # entry to the shortlist, never the final rank of a retained listing.
        db.execute("""CREATE OR REPLACE TEMP TABLE chosen AS
            SELECT p.*,(0.5*p.point+0.5*v.point)::DOUBLE+
              if(p.known,0.,0.75*ln(1+coalesce(supporters,0))) selection
            FROM pool_scores p JOIN audience_scores v USING(g,i)
            LEFT JOIN proximity USING(g,i)
            QUALIFY row_number() OVER(PARTITION BY g ORDER BY selection DESC,i)<=128""")
        db.unregister("audience_scores")
    if validation:
        db.execute("""INSERT INTO retrieval SELECT g,list(i ORDER BY selection DESC,i)[:100]
            FROM chosen GROUP BY g""")
    db.unregister("pool_scores")


class DirectRanker:
    def __init__(self, models):
        self.binary = scoring.booster(models / "point.ubj")
        self.ranking = scoring.booster(models / "list.ubj")
        self.tree = lgb.Booster(model_file=str(models / "tree.txt"))
        self.names = self.binary.feature_names
        if not self.names == self.ranking.feature_names == self.tree.feature_name():
            raise ValueError("Incompatible model schemas")

    def score(self, db):
        query = market.expanded("candidates", False, relation=True)
        rows = db.execute(query).fetchnumpy()
        return rows, self(rows)

    def __call__(self, rows):
        x = scoring.matrix(rows, self.names)
        p = self.binary.inplace_predict(x, predict_type="margin")
        q = self.ranking.inplace_predict(x, predict_type="margin")
        tree = self.tree.predict(x, num_threads=4)
        # Encourage discovery for buyers who usually contact sellers quickly.
        unseen = np.ma.getmaskarray(rows["last_age"])
        share = np.ma.filled(rows["fast_share"], 0.5)
        return p + 2 * q + tree + (0.25 + share) * unseen


class DiscoveryRanker:
    """Combine the anchor-specific prior with two pairs of wide-pool models."""

    def __init__(self, folder):
        self.prior = scoring.load_prior(folder / "models")
        self.visitor = scoring.load_models(folder / "visitor_models")

    def score(self, db):
        # The visitor branch and the smaller prior use different item pools.
        visitor = scoring.predict(db, "FROM candidates", self.visitor)
        db.execute("""CREATE OR REPLACE TEMP TABLE q AS
            FROM requests SEMI JOIN qc USING(g,u,a)""")
        query = shortlist.prior_features(db, 0)
        rows = db.execute(behavior.enrich(f"({query})", "true")).fetchnumpy()
        prior = scoring.predict_prior(rows, self.prior)
        db.register("prior", {"gid": rows["gid"], "i": rows["i"], "s": prior})
        db.register("visitor", visitor)
        # Items outside the smaller pool fall back to a rescaled rank margin.
        rows = db.execute("""SELECT c.*,v.point ap,v.pair aq,fast_share,
                c.point+2*c.pair+coalesce(s,3*c.pair-1.6) score
            FROM chosen c JOIN visitor v USING(g,i)
            JOIN (SELECT g,i,fast_share FROM candidates) USING(g,i) JOIN q USING(g)
            LEFT JOIN prior USING(gid,i)""").fetchnumpy()
        db.unregister("visitor")
        db.unregister("prior")
        return rows, scoring.adjusted(rows)


class HybridRanker:
    """Combine the two margin scales after matching candidates by key."""

    def __init__(self, folder):
        self.discovery = DiscoveryRanker(folder)
        self.direct = DirectRanker(folder / "retained_models")

    def score(self, db):
        rows, discovery = self.discovery.score(db)
        direct_rows, direct = self.direct.score(db)
        db.register(
            "discovery_scores", {"g": rows["g"], "i": rows["i"], "discovery": discovery}
        )
        db.register(
            "direct_scores",
            {"g": direct_rows["g"], "i": direct_rows["i"], "direct": direct},
        )
        result = db.execute(
            """SELECT * FROM discovery_scores JOIN direct_scores USING(g,i)"""
        ).fetchnumpy()
        db.unregister("discovery_scores")
        db.unregister("direct_scores")
        if len(result["g"]) != len(discovery):
            raise ValueError("Missing direct scores for the discovery shortlist")
        return result, 0.5 * result["discovery"] + result["direct"]


def load_rankers(folder, variant):
    if variant in ("discovery", "hybrid"):
        selectors = scoring.load_models(folder / "models")
        ranker = (
            DiscoveryRanker(folder) if variant == "discovery" else HybridRanker(folder)
        )
    else:
        selectors = [scoring.booster(folder / "models/point.ubj")]
        ranker = DirectRanker(folder / "retained_models")
    return selectors, ranker


def infer(db, selectors, ranker, batches=12, validation=False):
    sql = db.execute
    sql("CREATE TEMP TABLE ranked(g INT,ids INT[])")
    if validation:
        sql("CREATE TEMP TABLE retrieval(g INT,candidates INT[])")
    start = monotonic()
    visitor = None
    if isinstance(ranker, HybridRanker):
        proximity.prepare(db)
        visitor = ranker.discovery.visitor[0]
    for part in range(batches):
        select_candidates(db, part, batches, selectors, validation, visitor)
        joined = audience.enrich("FROM features SEMI JOIN chosen USING(g,i)")
        sql(f"CREATE OR REPLACE TEMP TABLE candidates AS {joined}")
        rows, score = ranker.score(db)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite margin")
        db.register("scored", {"g": rows["g"], "i": rows["i"], "s": score})
        sql("""INSERT INTO ranked SELECT g,list(i ORDER BY s DESC,i)[:10]
            FROM scored GROUP BY g""")
        db.unregister("scored")
        print("Ranked", part + 1, batches, round(monotonic() - start), flush=True)


def report(db):
    # Select the most recent anchor independently of its future labels.
    # Keep groups with no retrieved positives in both denominators.
    rows = db.execute("""SELECT truth,coalesce(ids,[]),coalesce(candidates,[])
        FROM requests JOIN contexts USING(g,u,a)
        LEFT JOIN ranked USING(g) LEFT JOIN retrieval USING(g)
        ORDER BY gid""").fetchall()
    ndcg = sum(evaluate(ids, truth)[0] for truth, ids, _ in rows)
    recall = sum(evaluate(items, truth)[1] for truth, _, items in rows)
    print(
        "Queries",
        len(rows),
        "NDCG@10",
        ndcg / len(rows),
        "Recall@100",
        recall / len(rows),
    )


def write_answer(db, path):
    rows = db.execute("""SELECT request_id,coalesce(ids,[]) FROM requests
          LEFT JOIN ranked USING(g) ORDER BY request_id""")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["request_id", "item_ids"])
        while group := rows.fetchmany(3000):
            writer.writerows((key, " ".join(map(str, items))) for key, items in group)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument(
        "--variant", choices=("direct", "discovery", "hybrid"), default="discovery"
    )
    parser.add_argument(
        "--replay-ties",
        action="store_true",
        help="Use the historical discovery tie breaks on the original test data",
    )
    parser.add_argument("--weights", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()
    if args.replay_ties and (args.validate or args.variant != "discovery"):
        parser.error("--replay-ties is only for discovery on the original test inputs")
    ties = args.weights / "view_ties.bin" if args.replay_ties else None
    if ties is not None and not ties.is_file():
        parser.error(f"Missing replay artifact {ties}")
    selectors, ranker = load_rankers(args.weights, args.variant)
    args.out.mkdir(exist_ok=True, parents=True)
    destination = args.out / "answer.csv"
    if not args.validate and destination.exists():
        parser.error(
            f"Refusing to overwrite {destination}. Choose a new --out directory."
        )
    start = monotonic()
    with TemporaryDirectory(dir=args.out) as tmp:
        path = Path(tmp) / "answer.csv"
        with duckdb.connect(str(Path(tmp) / "snapshot.db")) as db:
            db.execute("SET enable_progress_bar=false")
            snapshot(db, args.validate, variant=args.variant, ties=ties)
            print("Snapshot complete", round(monotonic() - start), flush=True)
            infer(db, selectors, ranker, validation=args.validate)
            if args.validate:
                report(db)
                return
            write_answer(db, path)
        with duckdb.connect() as verify:
            check(verify, main_only=path.parent)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print("SHA256", digest, "seconds", round(monotonic() - start), flush=True)
        path.replace(destination)


if __name__ == "__main__":
    main()
