"""Neural ranking conditioned on a fixed set of historically plausible alternatives."""

import hashlib
from pathlib import Path
from time import monotonic

import numpy as np

FIELDS = (
    "last_age",
    "recent",
    "fav",
    "strength",
    "near_ratio",
    "peer_rank",
    "short_pos",
    "fresh",
    "contacts",
    "favorites",
    "local_match",
)


def support(rows, groups, k=32):
    """Match the historical shortlist priority. Input ties are already in item order."""
    g = np.asarray(groups)
    if not len(g) or (np.diff(g) < 0).any():
        raise ValueError("Groups must be contiguous and ordered")
    v = {
        key: np.ma.asarray(rows[key], dtype=np.float64).filled(np.nan) for key in FIELDS
    }

    def z(x):
        return np.nan_to_num(x, nan=0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        score = (
            4 * z(np.exp(-v["last_age"] / 172800) / np.sqrt(v["recent"]))
            + 2.5 * z(np.exp(-v["fav"] / 604800))
            + 2.2 * z(v["strength"])
            + 1.7 * z(v["near_ratio"])
            + z(1.2 / np.sqrt(v["peer_rank"]))
            + z(1 / np.sqrt(v["short_pos"]))
            + z(
                0.25
                * np.exp(-v["fresh"] / 64800)
                * np.log(1 + v["contacts"] + 0.15 * v["favorites"])
            )
            + 0.1 * z(v["local_match"])
        )
    order = np.lexsort((-score, g))
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    rank = np.arange(len(g)) - np.repeat(starts, np.diff(np.r_[starts, len(g)]))
    keep = np.zeros(len(g), dtype=bool)
    keep[order[rank < k]] = True
    return keep


def train():
    import torch
    import torch.nn.functional as F
    from torch import nn

    from fit_temporal import pieces
    from temporal_codec import encode

    if Path.cwd() != Path("/content") or not torch.cuda.is_available():
        raise RuntimeError("Run training on Colab GPU")
    device = "cuda"
    torch.manual_seed(516)
    torch.set_num_threads(2)
    start = monotonic()
    with np.load("encoding.npz", allow_pickle=False) as archive:
        cuts = archive["cuts"]
        names = archive["features"].tolist()
    shape = (3902504, len(names))
    data = np.empty(shape, np.uint8)
    meta = np.empty((shape[0], 5), np.float32)
    keep = np.empty(shape[0], bool)
    pos = 0
    sizes = []
    check = hashlib.sha256()
    for part, frame in enumerate(pieces()):
        g = frame["g"].to_numpy()
        end = pos + len(g)
        if list(frame)[6:] != names:
            raise ValueError("Feature mismatch")
        keep[pos:end] = support(frame, g)
        meta[pos:end] = frame.iloc[:, 1:6].to_numpy(dtype=np.float32)
        data[pos:end] = encode(frame.iloc[:, 6:].to_numpy(dtype=np.float32), cuts)
        sizes.extend(np.diff(np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]))
        check.update(np.asarray(g[meta[pos:end, 0] == 1], dtype="<i4").tobytes())
        pos = end
        if part % 8 == 7:
            print("Choice rows", pos, round(monotonic() - start), flush=True)
    if (
        pos != len(data)
        or np.any(meta[keep, 2] != 1)
        or keep.sum() != np.minimum(sizes, 32).sum()
    ):
        raise ValueError("Invalid reference set")
    if (
        check.hexdigest()
        != "c7d4949039ffb54ab4eb3197863efd8989172429fc86dd01e737516f259a7ead"
    ):
        raise ValueError("Positive alignment")
    if (
        hashlib.sha256(Path("bins.npy").read_bytes()).hexdigest()
        != "31b45332748433a487e93b21d55468b8451ad247c302eb94e4f692c3d47fe488"
    ):
        raise ValueError("Time labels")
    when = np.zeros(len(data), np.int64)
    when[meta[:, 0] == 1] = np.load("bins.npy", allow_pickle=False)
    print("Choices", keep.sum(), flush=True)

    class Choice(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(2 * len(names), 160),
                nn.LayerNorm(160),
                nn.SiLU(),
                nn.Dropout(0.13),
            )
            self.context = nn.Linear(160, 52)
            self.final = nn.Sequential(
                nn.Linear(160 + 96, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(0.11),
                nn.Linear(96, 5),
            )

        def forward(self, x, ix, k, num):
            h = self.enc(x)
            proj = self.context(h)
            w = proj[:, :4].clamp(-8, 8).exp() * k[:, None]
            value = proj[:, 4:].reshape(-1, 4, 12)
            sums = torch.zeros(num, 4, device=device).index_add_(0, ix, w)
            pooled = torch.zeros(num, 4, 12, device=device).index_add_(
                0, ix, w[:, :, None] * value
            )
            shared = (pooled / sums[:, :, None])[ix]
            return self.final(
                torch.cat((h, shared.flatten(1), (shared * value).flatten(1)), dim=1)
            )

    model = Choice().to(device)

    def transform(c):
        return torch.cat(((c.float() - 98) / 98, (c == 0).float()), dim=1)

    codes = torch.as_tensor(data, device=device)
    labels = torch.as_tensor(meta, device=device)
    support_mask = torch.as_tensor(keep, device=device)
    timing = torch.as_tensor(when, device=device)
    counts = torch.as_tensor(np.asarray(sizes), device=device)
    offsets = counts.cumsum(0) - counts
    sample = transform(codes[::23])
    mu = sample.mean(0)
    std = sample.std(0).clamp(min=0.1)
    ideal = torch.cat(
        [
            torch.zeros(1, device=device),
            torch.cumsum(1 / torch.log2(2 + torch.arange(10, device=device)), 0),
        ]
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 12, eta_min=0.00012)
    for epoch in range(12):
        total = 0.0
        for groups in torch.randperm(len(counts), device=device).split(128):
            n_groups = len(groups)
            lengths = counts[groups]
            ix = torch.arange(n_groups, device=device).repeat_interleave(lengths)
            ids = (
                offsets[groups][ix]
                + torch.arange(len(ix), device=device)
                - (lengths.cumsum(0) - lengths)[ix]
            )
            x = ((transform(codes[ids]) - mu) / std).clamp(-6, 6)
            y, n, w, v, f = labels[ids].T
            out = model(x, ix, support_mask[ids], n_groups)
            score = torch.logsumexp(out[:, :3], dim=1)
            peak = torch.full((n_groups,), -1e9, device=device).scatter_reduce_(
                0, ix, score.detach(), "amax"
            )
            denom = torch.zeros_like(peak).scatter_add_(
                0, ix, (score - peak[ix]).exp() * w
            )
            per = peak[ix] + denom.log()[ix] - score
            clock = F.cross_entropy(out[:, :3], timing[ids], reduction="none")
            ranking = (
                (per + 0.30 * clock) * y / ideal[n.long().clamp(max=10)]
            ).sum() / n_groups
            z = torch.cat([score[:, None], out[:, 3:]], dim=1)
            bce = F.binary_cross_entropy_with_logits(
                z - 4, torch.stack([y, v, f], dim=1), reduction="none"
            )
            bce = (bce * w[:, None]).sum(0) / n_groups
            loss = ranking + 0.12 * bce[0] + 0.025 * bce[1] + 0.08 * bce[2]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            total += loss.detach() * n_groups
        sched.step()
        print(
            "Choice epoch",
            epoch + 1,
            round(float(total / len(counts)), 5),
            round(monotonic() - start),
            flush=True,
        )
    model.eval()
    probe = np.random.default_rng(42).integers(0, 197, (64, len(names)), dtype=np.uint8)
    probe[::2, ::2] = 0
    with torch.no_grad():
        i = torch.arange(64, device=device)
        test = ((transform(torch.as_tensor(probe, device=device)) - mu) / std).clamp(
            -6, 6
        )
        result = model(test, i // 16, i % 3 != 0, 4)
    np.savez(
        "choice.npz",
        probe=result.cpu().numpy(),
        mu=mu.cpu().numpy(),
        std=std.cpu().numpy(),
        **{k: v.cpu().numpy() for k, v in model.state_dict().items()},
    )
    print(
        "Choice saved",
        hashlib.sha256(Path("choice.npz").read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    train()
