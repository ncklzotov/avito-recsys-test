"""CPU inference shared by the batch pipeline and offline experiments."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb


def booster(path):
    model = xgb.Booster()
    model.load_model(path)
    model.set_param({"nthread": 4, "device": "cpu"})
    return model


def matrix(rows, names):
    # The feature order is part of each frozen model. Preserve missing values.
    return np.column_stack(
        [np.ma.asarray(rows[k], dtype=np.float32).filled(np.nan) for k in names]
    )


def load_models(folder="outputs/models"):
    models = [booster(Path(folder) / f"{stem}.ubj") for stem in ("point", "list")]
    if models[0].feature_names != models[1].feature_names:
        raise ValueError(f"Incompatible binary and ranking models in {folder}")
    return models


def predict(db, statement, models):
    """Return one or both raw XGBoost margins for each buyer group and item."""
    rows = db.execute(statement).fetchnumpy()
    x = matrix(rows, models[0].feature_names)
    scores = {
        "g": rows["g"],
        "i": rows["i"],
        "known": ~np.ma.getmaskarray(rows["last_age"]),
        "point": models[0].inplace_predict(x, predict_type="margin"),
    }
    if len(models) == 2:
        scores["pair"] = models[1].inplace_predict(x, predict_type="margin")
    return scores


def load_prior(folder=Path("outputs/models")):
    large, small = [
        lgb.Booster(model_file=str(folder / name))
        for name in ("context.txt", "recent.txt")
    ]
    gpu = booster(folder / "gpu.ubj")
    if not large.feature_name() == small.feature_name() == gpu.feature_names:
        raise ValueError(f"Incompatible anchor models in {folder}")
    return large, small, gpu


def predict_prior(rows, ensemble):
    large, small, gpu = ensemble
    x = matrix(rows, large.feature_name())
    return (
        large.predict(x, num_threads=4)
        + gpu.inplace_predict(x)
        + small.predict(x, num_threads=4)
    )


def adjusted(x, boost=True):
    """Blend audience margins, keeping the anchor prior and its fallback fixed."""
    correction = (x["ap"] - x["point"]) + 2 * (x["aq"] - x["pair"])
    result = x["score"].astype(float) + 0.75 * correction
    if boost:
        # A buyer without measured contact history gets the neutral share.
        result += 1.5 * np.ma.filled(x["fast_share"], 0.5) * ~x["known"]
    if np.ma.count_masked(result) or not np.isfinite(result).all():
        raise ValueError("Invalid discovery score")
    return result
