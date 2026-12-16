"""Evaluate the frozen choice model. No labels enter the support-set calculation."""

from time import monotonic

import duckdb
import numpy as np
from scipy.special import expit, logsumexp

from fit_choice import FIELDS, support
from horizon_labels import OUT
from temporal_data import ROOT


def choice(codes, g, mask, params):
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    sizes = np.diff(np.r_[starts, len(g)])
    if not np.all(np.add.reduceat(mask.astype(int), starts) > 0):
        raise ValueError("Empty context")

    def linear(x, key):
        return x @ params[key + ".weight"].T + params[key + ".bias"]

    def hidden(x, key):
        z = linear(x, key + ".0")
        z -= z.mean(axis=1, keepdims=True)
        z /= np.sqrt((z * z).mean(axis=1, keepdims=True) + 1e-5)
        z = z * params[key + ".1.weight"] + params[key + ".1.bias"]
        return z * expit(z)

    c = codes.astype(np.float32)
    raw = np.concatenate([(c - 98) / 98, (c == 0).astype(np.float32)], axis=1)
    h = hidden(np.clip((raw - params["mu"]) / params["std"], -6, 6), "enc")
    proj = linear(h, "context")
    weights = np.exp(np.clip(proj[:, :4], -8, 8)) * mask[:, None]
    value = proj[:, 4:].reshape(-1, 4, 12)
    total = np.add.reduceat(weights, starts, axis=0)
    pooled = (
        np.add.reduceat(weights[:, :, None] * value, starts, axis=0) / total[:, :, None]
    )
    shared = np.repeat(pooled, sizes, axis=0)
    features = np.concatenate(
        [h, shared.reshape(len(h), -1), (shared * value).reshape(len(h), -1)], axis=1
    )
    return linear(hidden(features, "final"), "final.4")


def load_choice():
    with np.load(OUT / "choice.npz", allow_pickle=False) as archive:
        params = dict(archive)
    probe = np.random.default_rng(42).integers(0, 197, (64, 269), dtype=np.uint8)
    probe[::2, ::2] = 0
    i = np.arange(64)
    np.testing.assert_allclose(
        choice(probe, i // 16, i % 3 != 0, params),
        params["probe"],
        rtol=1.0e-5,
        atol=5.0e-5,
    )
    print("Probe passed", flush=True)
    return params


def predict_choice(codes, g, mask, params):
    # Keep every query in a single batch even for long lists.
    boundaries = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
    idx = np.unique(
        boundaries[np.searchsorted(boundaries, np.arange(0, len(g), 24576))]
    )
    blocks = []
    for a, b in zip(idx, np.r_[idx[1:], len(g)], strict=True):
        if b > a:
            blocks.append(choice(codes[a:b], g[a:b], mask[a:b], params))
    # The first three mutually exclusive contact windows compete with no contact.
    pred = logsumexp(np.concatenate(blocks)[:, :3], axis=1)
    if len(pred) != len(g) or not np.isfinite(pred).all():
        raise ValueError("Incomplete scores")
    return pred


def replay():
    start = monotonic()
    params = load_choice()
    with duckdb.connect() as db:
        db.execute("SET threads=2; SET memory_limit='1GB'")
        for day in (3, 2, 1):
            folder = OUT / f"choice{day}"
            folder.mkdir(exist_ok=True)
            for part in range(8):
                out = folder / f"{part}.parquet"
                if out.is_file():
                    raise FileExistsError(out)
                x = db.execute(f"""SELECT g,i,{",".join(FIELDS)}
                  FROM '{ROOT}/eval{day}/{part}.parquet' ORDER BY g,i""").fetchnumpy()
                with np.load(OUT / f"codes{day}/{part}.npz", allow_pickle=False) as z:
                    for key in ["g", "i"]:
                        np.testing.assert_array_equal(x[key], z[key])
                    codes = z["codes"]
                g = x["g"]
                mask = support(x, g)
                pred = predict_choice(codes, g, mask, params)
                db.register("margins", {"g": g, "i": x["i"], "choice": pred})
                db.execute(
                    f"COPY margins TO '{out.as_posix()}' (FORMAT PARQUET,COMPRESSION ZSTD)"
                )
                db.unregister("margins")
                print(day, part, round(monotonic() - start), flush=True)


if __name__ == "__main__":
    replay()
