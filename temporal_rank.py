"""CPU inference for the tree ensemble and pointwise networks."""

import argparse
from time import monotonic

import duckdb
import numpy as np
from scipy.special import expit

import scoring
from temporal_codec import encode
from temporal_data import ROOT


def funnel(activity, conversion):
    """Logit of P(any action) times P(message given an action)."""
    return activity + conversion - np.logaddexp(0.0, np.logaddexp(activity, conversion))


def blend_components(x):
    """The offline ablations use the same intermediate scores as inference."""
    trees = (x["links"] + x["deep"]) * 0.5
    combined = trees
    if "net4" in x:
        net = x["net4"]
        if "net10" in x:
            net = (net + x["net10"]) * 0.5
        combined = 0.75 * trees + 0.25 * net
    product = funnel(x["activity"], x["conversion"])
    # Only switch the specialist by familiarity. Switching the neural
    # component as well would shift the two groups onto different scales.
    specialist = np.where(x["known"], trees, x["unseen"])
    return {
        "trees": trees,
        "combined": combined,
        "funnel": product,
        "specialist": specialist,
        "blend": 0.5 * combined + 0.25 * product + 0.25 * specialist,
    }


def neural(codes, params):
    """Match the two hidden layers in eval mode, with dropout disabled."""
    c = codes.astype(np.float32)
    raw = np.concatenate([(c - 98) / 98, (c == 0).astype(np.float32)], axis=1)
    x = np.clip((raw - params["mu"]) / params["std"], -6, 6)
    for linear, norm in [(0, 1), (4, 5)]:
        x = x @ params[f"{linear}.weight"].T + params[f"{linear}.bias"]
        x -= x.mean(axis=1, keepdims=True)
        x /= np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-5)
        x = x * params[f"{norm}.weight"] + params[f"{norm}.bias"]
        x *= expit(x)
    return x @ params["8.weight"].T + params["8.bias"]


class Models:
    def __init__(self, folder):
        with np.load(folder / "encoding.npz", allow_pickle=False) as archive:
            self.names = archive["features"].tolist()
            self.cuts = archive["cuts"]
        self.trees = {
            name: scoring.booster(folder / f"{name}.ubj")
            for name in (
                "reference",
                "links",
                "deep",
                "activity",
                "conversion",
                "unseen",
            )
        }
        for name, model in self.trees.items():
            if model.feature_names != self.names[: 186 if name == "reference" else 269]:
                raise ValueError(f"{name} schema differs")
        self.networks = {}
        for path in sorted(folder.glob("net*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                self.networks[path.stem] = dict(archive)
            params = self.networks[path.stem]
            test = np.random.default_rng(42).integers(
                0, 197, (32, len(self.names)), dtype=np.uint8
            )
            test[::2, ::2] = 0
            np.testing.assert_allclose(
                neural(test, params), params["probe"], atol=5e-5, rtol=1e-5
            )

    def predict(self, rows):
        n = len(rows["i"])
        output = {key: rows[key] for key in ("g", "i")}
        output["known"] = ~np.ma.getmaskarray(rows["last_age"])
        output["fast_share"] = np.ma.filled(rows["fast_share"], 0.5)
        output["support"] = np.ma.filled(rows["voters"], 0.0)
        scores = {name: [] for name in self.trees}
        for name in self.networks:
            scores[name] = []
            scores[name + "_view"] = []
            scores[name + "_save"] = []
        for start in range(0, n, 32768):
            sl = slice(start, start + 32768)
            data = scoring.matrix({k: rows[k][sl] for k in self.names}, self.names)
            codes = encode(data, self.cuts)
            for name, model in self.trees.items():
                scores[name].append(
                    model.inplace_predict(
                        codes[:, : model.num_features()],
                        missing=0,
                        predict_type="margin",
                    )
                )
            for name, params in self.networks.items():
                pred = neural(codes, params)
                for j, suffix in enumerate(("", "_view", "_save")):
                    scores[name + suffix].append(pred[:, j])
        for name, parts in scores.items():
            values = np.concatenate(parts)
            if not np.isfinite(values).all():
                raise ValueError(f"Bad scores {name}")
            output[name] = values
        return output


def replay(days):
    models = Models(ROOT / "models")
    start = monotonic()
    with duckdb.connect() as db:
        db.execute("SET threads=3; SET memory_limit='2GB'")
        for day in days:
            folder = ROOT / f"scores{day}"
            folder.mkdir(exist_ok=True)
            for part in range(8):
                out = folder / f"{part}.parquet"
                if out.exists():
                    raise FileExistsError(out)
                # The label and label count cannot reach the scorer.
                rows = db.execute(f"""SELECT * EXCLUDE(target,n)
                    FROM '{ROOT}/eval{day}/{part}.parquet'""").fetchnumpy()
                scores = models.predict(rows)
                db.register("margins", scores)
                db.execute(
                    f"COPY margins TO '{out.as_posix()}' (FORMAT PARQUET,COMPRESSION ZSTD)"
                )
                db.unregister("margins")
                del rows, scores
                print(day, part, round(monotonic() - start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, choices=(1, 2, 3), nargs="+")
    replay(parser.parse_args().days)
