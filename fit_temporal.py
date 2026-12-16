"""Train out-of-time ablations in an authorized temporary Colab runtime."""

import gc
import hashlib
import io
import json
import zipfile
from pathlib import Path
from time import monotonic

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from temporal_codec import encode

META = ["g", "target", "n", "sample_weight", "viewed", "liked_next"]
ROOT = Path("/content")
TREE_NAMES = ["reference", "links", "deep", "activity", "conversion", "unseen"]


def pieces():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    archives = [f"fit{day}_{part}.zip" for day in range(4, 11) for part in range(2)]
    if set(manifest) != set(archives):
        raise ValueError("Unexpected fold list")
    for name in archives:
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError("Mismatched archive")
        with zipfile.ZipFile(path) as archive:
            if len(archive.namelist()) != 4:
                raise ValueError("Bad training archive")
            for part in sorted(archive.namelist()):
                yield pq.read_table(
                    io.BytesIO(archive.read(part)), use_threads=False
                ).to_pandas()


def load():
    # Build cuts on training folds only. This bounds GPU memory and preserves
    # repeated values such as zero contact counts. Missing is a separate bin.
    start = monotonic()
    samples = []
    names = None
    n = 0
    for frame in pieces():
        if names is None:
            names = list(frame)[6:]
        if (
            list(frame) != META + names
            or len(names) != 269
            or {
                "u",
                "i",
                "r",
                "a",
                "m",
                "l",
                "user_id",
                "item_id",
                "gid",
                "request_id",
                "truth",
                *META,
            }.intersection(names)
        ):
            raise ValueError("Training schema")
        samples.append(frame.iloc[::64, 6:].to_numpy(dtype=np.float32, copy=True))
        n += len(frame)
    levels = np.r_[0.0001, 0.001, np.arange(1, 192) / 192, 0.999, 0.9999]
    reference = np.concatenate(samples)
    cuts = np.nanquantile(reference, levels, axis=0).T.astype(np.float32)
    cuts = np.ascontiguousarray(np.nan_to_num(cuts, nan=0.0))
    del reference, samples, frame
    np.savez("encoding.npz", features=np.asarray(names), cuts=cuts)
    print("Schema", n, len(names), round(monotonic() - start), flush=True)
    data = np.empty((n, len(names)), np.uint8)
    meta = np.empty((n, 5), np.float32)
    sizes = []
    pos = 0
    for part, frame in enumerate(pieces()):
        g = frame["g"].to_numpy()
        if np.any(np.diff(g) < 0):
            raise ValueError("Unsorted training groups")
        sizes.extend(np.diff(np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(frame)]))
        end = pos + len(g)
        data[pos:end] = encode(frame.iloc[:, 6:].to_numpy(dtype=np.float32), cuts)
        meta[pos:end] = frame.iloc[:, 1:6].to_numpy(dtype=np.float32)
        pos = end
        if part % 8 == 7:
            print("Encoded", part + 1, pos, round(monotonic() - start), flush=True)
    sizes = np.array(sizes, dtype=np.int64)
    if pos != n or sizes.sum() != n or np.any(meta[:, 1] < 1):
        raise ValueError("Row count or target count mismatch")
    print(
        "Groups", len(sizes), "contact,view,save", meta[:, [0, 3, 4]].sum(0), flush=True
    )
    return data, meta, sizes, names


class MatrixBatches(xgb.DataIter):
    """Bound intermediate allocations when constructing the weighted sketch."""

    def __init__(self, data, y, w, take, cuda):
        super().__init__(release_data=True)
        self.data = data
        self.target = y
        self.weight = w.astype(np.float32)
        self.rows = None if isinstance(take, slice) else np.flatnonzero(take)
        self.n = len(y) if self.rows is None else len(self.rows)
        if cuda:
            import cupy

            self.xp = cupy
        else:
            self.xp = np
        self.reset()

    def reset(self):
        self.pos = 0
        self.current = None

    def next(self, input_data):
        if self.pos >= self.n:
            return False
        end = min(self.pos + 65536, self.n)
        idx = slice(self.pos, end) if self.rows is None else self.rows[self.pos : end]
        self.current = tuple(
            self.xp.asarray(np.ascontiguousarray(a[idx]))
            for a in (self.data, self.target, self.weight)
        )
        input_data(data=self.current[0], label=self.current[1], weight=self.current[2])
        self.pos = end
        return True


def trees(data, meta, names, cuda):
    target, n, weight = meta.T[:3]
    ideal = np.r_[0.0, np.cumsum(1 / np.log2(2 + np.arange(10)))]
    w = weight / ideal[np.minimum(n.astype(int), 10)]
    # Include messages even if the data have no preceding view.
    active = (target + meta[:, 3] + meta[:, 4]) > 0
    unknown = data[:, names.index("last_age")] == 0
    print(
        "Any action, messages without a view, unfamiliar positives",
        active.sum(),
        ((target == 1) & (meta[:, 3] == 0)).sum(),
        target[unknown].sum(),
        flush=True,
    )
    for name, width, depth, seed, rounds in [
        ("reference", 186, 6, 325, 210),
        ("links", 269, 6, 325, 210),
        ("deep", 269, 8, 993, 160),
        ("activity", 269, 6, 692, 210),
        ("conversion", 269, 5, 974, 150),
        ("unseen", 269, 6, 381, 210),
    ]:
        started = monotonic()
        take = {"conversion": active, "unseen": unknown}.get(name, slice(None))
        y = active.astype(np.float32) if name == "activity" else target
        # Sampling weights correct the binary loss. The separate ideal gain
        # factor downweights queries with many eligible contacts.
        batches = MatrixBatches(data[:, :width], y, w, take, cuda)
        matrix = xgb.QuantileDMatrix(
            batches,
            max_bin=128,
            nthread=2,
            missing=0,
        )
        if matrix.num_row() != batches.n or matrix.num_col() != width:
            raise ValueError("Incomplete quantile matrix")
        matrix.feature_names = names[:width]
        del batches
        print(
            "Matrix",
            name,
            matrix.num_row(),
            width,
            round(monotonic() - started),
            flush=True,
        )
        cfg = {
            "tree_method": "hist",
            "device": "cuda" if cuda else "cpu",
            "max_bin": 128,
            "objective": "binary:logistic",
            "max_depth": depth,
            "eta": 0.055 if depth <= 6 else 0.06,
            "min_child_weight": 8,
            "reg_lambda": 8,
            "subsample": 0.90,
            "colsample_bytree": 0.78,
            "seed": seed,
            "nthread": 2,
        }
        model = xgb.train(cfg, matrix, num_boost_round=rounds)
        if cuda and '"device":"cuda' not in model.save_config():
            raise ValueError("Unexpected execution device")
        model.save_model(name + ".ubj")
        imp = model.get_score(importance_type="gain")
        print(
            name,
            round(monotonic() - started),
            "new signals",
            sorted(
                ((k, round(v, 2)) for k, v in imp.items() if k in names[186:]),
                key=lambda v: -v[1],
            )[:10],
            flush=True,
        )
        del matrix, model
        gc.collect()
        if cuda:
            import cupy

            cupy.get_default_memory_pool().free_all_blocks()
    bundle(False)


def network(data, meta, sizes, cuda, *, times=None, time_weight=0.0, checkpoint=None):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(73)
    torch.set_num_threads(2)
    device = "cuda" if cuda else "cpu"
    if (times is None) != (checkpoint is None):
        raise ValueError("Time labels and destination must be supplied together")
    if times is not None:
        time_labels = torch.as_tensor(times, dtype=torch.long, device=device)
    # Preserve complete groups in every batch. Each of three heads sees the
    # same representation, but the heads have separate logits and labels.
    model = nn.Sequential(
        nn.Linear(data.shape[1] * 2, 192),
        nn.LayerNorm(192),
        nn.SiLU(),
        nn.Dropout(0.16),
        nn.Linear(192, 96),
        nn.LayerNorm(96),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(96, 3 if times is None else 5),
    ).to(device)
    codes = torch.as_tensor(data, device=device)
    labels = torch.as_tensor(meta, device=device)
    cnt = torch.as_tensor(sizes, device=device)
    starts = cnt.cumsum(0) - cnt

    def transform(c):
        return torch.cat(((c.float() - 98) / 98, (c == 0).float()), dim=-1)

    sample = transform(codes[::23])
    mu = sample.mean(0)
    std = sample.std(0).clamp(min=0.1)
    ideal = torch.cat(
        [
            torch.zeros(1, device=device),
            torch.cumsum(1 / torch.log2(2 + torch.arange(10, device=device)), 0),
        ]
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    epochs = 10 if cuda else 4
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    start = monotonic()
    for epoch in range(epochs):
        loss_sum = torch.zeros((), device=device)
        for groups in torch.randperm(len(cnt), device=device).split(128):
            lengths = cnt[groups]
            group_ix = torch.arange(len(groups), device=device).repeat_interleave(
                lengths
            )
            offsets = (
                torch.arange(len(group_ix), device=device)
                - (lengths.cumsum(0) - lengths)[group_ix]
            )
            ids = starts[groups][group_ix] + offsets
            x = ((transform(codes[ids]) - mu) / std).clamp(-6, 6)
            y, n, w, v, f = labels[ids].T
            z = model(x)
            time_loss = 0.0
            if times is not None:
                # Mutually exclusive first-message intervals share one
                # no-contact outcome. The total log-odds remain a scalar.
                logits = z[:, :3]
                ce = F.cross_entropy(logits, time_labels[ids], reduction="none")
                time_loss = (
                    time_weight
                    * (y * ce / ideal[n.long().clamp(max=10)]).sum()
                    / len(groups)
                )
                z = torch.cat(
                    [torch.logsumexp(logits, dim=1, keepdim=True), z[:, 3:]], dim=1
                )
            # Importance-sampled softmax partition. The observed contact
            # numerator contains every retrieved positive exactly once.
            score = z[:, 0]
            max_z = torch.full_like(groups, -1e9, dtype=torch.float).scatter_reduce_(
                0, group_ix, score.detach(), "amax"
            )
            denom = torch.zeros_like(max_z).scatter_add_(
                0, group_ix, torch.exp(score - max_z[group_ix]) * w
            )
            log_prob = score - max_z[group_ix] - denom.log()[group_ix]
            list_loss = -(y * log_prob / ideal[n.long().clamp(max=10)]).sum() / len(
                groups
            )
            bce = F.binary_cross_entropy_with_logits(
                z - 4, torch.stack([y, v, f], dim=1), reduction="none"
            )
            bce = (bce * w[:, None]).sum(0) / len(groups)
            loss = list_loss + 0.12 * bce[0] + 0.025 * bce[1] + 0.08 * bce[2]
            if times is not None:
                loss = loss + time_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            loss_sum += loss.detach() * len(groups)
        schedule.step()
        print(
            "Epoch",
            epoch + 1,
            round(float(loss_sum / len(cnt)), 5),
            round(monotonic() - start),
            flush=True,
        )
        if epoch + 1 == epochs or (epoch == 3 and times is None):
            # Only synthetic inputs cross back with the trained weights.
            model.eval()
            test = np.random.default_rng(42).integers(
                0, 197, (32, data.shape[1]), dtype=np.uint8
            )
            test[::2, ::2] = 0
            with torch.no_grad():
                probe = model(
                    (
                        (transform(torch.as_tensor(test, device=device)) - mu) / std
                    ).clamp(-6, 6)
                )
            model.train()
            np.savez(
                checkpoint or f"net{epoch + 1}.npz",
                mu=mu.cpu().numpy(),
                std=std.cpu().numpy(),
                probe=probe.cpu().numpy(),
                **{k: v.cpu().numpy() for k, v in model.state_dict().items()},
            )
    if times is None:
        bundle(True)


def bundle(include_network):
    files = ["encoding.npz"] + [f"{name}.ubj" for name in TREE_NAMES]
    if include_network:
        files += sorted(str(p) for p in Path(".").glob("net*.npz"))
    with zipfile.ZipFile("temporal.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path)
    print(
        "Sealed",
        files,
        hashlib.sha256(Path("temporal.zip").read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    import torch

    if Path.cwd() != ROOT:
        raise RuntimeError("Training must run in Colab")
    cuda = torch.cuda.is_available()
    print(
        "Device",
        torch.cuda.get_device_name() if cuda else "CPU",
        xgb.__version__,
        torch.__version__,
        flush=True,
    )
    data, meta, sizes, names = load()
    trees(data, meta, names, cuda)
    network(data, meta, sizes, cuda)
