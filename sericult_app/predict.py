"""SeriCult prediction module.

Loads models/sericult_bundle.joblib (saved by the notebook) and predicts
cocoon_weight, shell_ratio and filament_length from rearing conditions.
The Streamlit app (next step) only needs the functions in this file.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def _models_dir():
    """The folder holding the saved model. Looks next to this file first, then in the project root
    (the notebook saves to the project root, so no manual copying is needed)."""
    for d in (HERE / "models", HERE.parent / "models"):
        if (d / "sericult_bundle.joblib").exists():
            return d
    return HERE / "models"


BUNDLE_PATH = _models_dir() / "sericult_bundle.joblib"

# Limits the simulated data can take; likely ranges are kept inside them.
TARGET_BOUNDS = {"cocoon_weight": (0.9, 10.0), "shell_ratio": (0.15, 0.25), "filament_length": (550.0, 960.0)}

# Batch grade from predicted cocoon weight (g). 1.5 g is the good/poor cutoff used in the notebook.
GRADE_CUTOFFS = (1.2, 1.5)

BREEDS = ["bivoltine", "multivoltine", "hybrid"]

# Hard limits: values outside these are impossible or meaningless -> error.
HARD_LIMITS = {
    "temperature": (0, 50),        # degrees C
    "humidity": (0, 100),          # % relative humidity
    "leaf_quality": (1, 10),
    "feeding_frequency": (1, 8),   # feedings per day
    "larval_density": (1, 10),
    "instar_duration": (1, 14),    # days
}
# Training ranges (what the simulator produced). Outside these the model is guessing.
TRAIN_RANGES = {
    "temperature": (12, 40),
    "humidity": (43, 99),
    "leaf_quality": (1, 10),
    "feeding_frequency": (2, 5),
    "larval_density": (1, 10),
    "instar_duration": (3, 7),
}
INPUT_COLUMNS = list(HARD_LIMITS) + ["breed"]

_bundle = None


def load_bundle(path=BUNDLE_PATH):
    """Load the saved bundle once and reuse it."""
    global _bundle
    if _bundle is None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {path}. Run the notebook's last cell to create it.")
        _bundle = joblib.load(path)
    return _bundle


def _check_row(row):
    """Validate one input dict. Returns a list of warning strings, raises ValueError on bad input."""
    missing = [c for c in INPUT_COLUMNS if c not in row or pd.isna(row[c])]
    if missing:
        raise ValueError(f"Missing values for: {', '.join(missing)}")
    if row["breed"] not in BREEDS:
        raise ValueError(f"breed must be one of {BREEDS}, got {row['breed']!r}")
    warnings = []
    for col, (lo, hi) in HARD_LIMITS.items():
        try:
            v = float(row[col])
        except (TypeError, ValueError):
            raise ValueError(f"{col} must be a number, got {row[col]!r}")
        if not lo <= v <= hi:
            raise ValueError(f"{col} must be between {lo} and {hi}, got {v}")
        tlo, thi = TRAIN_RANGES[col]
        if not tlo <= v <= thi:
            warnings.append(
                f"{col}={v:g} is outside the range the model was trained on ({tlo}-{thi}); treat the result with caution.")
    return warnings


def _to_features(df):
    """Raw input DataFrame -> scaled feature matrix in the exact column order used in training."""
    b = load_bundle()
    X = df[list(HARD_LIMITS)].astype(float).copy()
    for breed in BREEDS:
        X[f"breed_{breed}"] = (df["breed"] == breed).astype(float)
    X = X[b["feature_cols"]]
    X[b["numeric_cols"]] = b["feature_scaler"].transform(X[b["numeric_cols"]])
    return X


def _predict_frame(df):
    """Predict for rows that are already known to be valid. Returns inputs + three predicted columns."""
    b = load_bundle()
    pred = b["target_scaler"].inverse_transform(b["model"].predict(_to_features(df)))
    out = df[INPUT_COLUMNS].copy()
    for j, t in enumerate(b["targets"]):
        out[f"predicted_{t}"] = pred[:, j]
    return out


def predict_batch(df):
    """Predict for many rows. Returns the input rows plus the three predicted columns.
    Raises ValueError (with the row number) if any row is invalid."""
    load_bundle()
    df = df.reset_index(drop=True)
    absent = [c for c in INPUT_COLUMNS if c not in df.columns]
    if absent:
        raise ValueError(f"CSV is missing columns: {', '.join(absent)}")
    for i, row in df.iterrows():
        try:
            _check_row(row)
        except ValueError as e:
            raise ValueError(f"Row {i + 1}: {e}") from None
    return _predict_frame(df)


def grade(weight):
    """'Good', 'Average' or 'Poor' from a predicted cocoon weight in grams."""
    low, high = GRADE_CUTOFFS
    return "Good" if weight >= high else "Average" if weight >= low else "Poor"


def predict_one(**conditions):
    """Predict for one batch. Example:
        predict_one(temperature=25, humidity=68, leaf_quality=8,
                    feeding_frequency=4, larval_density=3,
                    instar_duration=5, breed="hybrid")
    Returns {"predictions": {...}, "ranges": {...}, "grade": "Good", "warnings": [...]}.
    "ranges" holds a likely (low, high) per target: the 10th to 90th percentile of the model's errors on
    held-out batches added to the prediction, so about 80% of real outcomes should fall inside.
    It is None if the saved bundle has no error band (re-run the notebook's last cell)."""
    warnings = _check_row(conditions)
    row = pd.DataFrame([conditions])
    res = _predict_frame(row).iloc[0]
    b = load_bundle()
    preds = {t: float(res[f"predicted_{t}"]) for t in b["targets"]}
    rq = b.get("residual_q")
    ranges = None
    if rq:
        ranges = {t: (max(preds[t] + rq[t][0], TARGET_BOUNDS[t][0]), min(preds[t] + rq[t][1], TARGET_BOUNDS[t][1]))
                  for t in preds}
    return {"predictions": preds, "ranges": ranges,
            "grade": grade(preds["cocoon_weight"]), "warnings": warnings}


def what_if_curve(feature, low, high, base, target="cocoon_weight", points=60):
    """Vary one numeric feature across [low, high] while holding the rest at `base`.
    Used for the app's what-if plot. Returns (values, predictions)."""
    if feature not in HARD_LIMITS:
        raise ValueError(f"feature must be one of {list(HARD_LIMITS)}")
    vals = np.linspace(low, high, points)
    rows = pd.DataFrame([{**base, feature: v} for v in vals])
    out = predict_batch(rows)
    return vals, out[f"predicted_{target}"].to_numpy()


_explainer = None


def explain_one(**conditions):
    """Explain a cocoon_weight prediction with SHAP.
    Returns {"base": g, "prediction": g, "contributions": [{"feature", "value", "effect"}, ...]}
    where each effect is how many grams that condition added to (or removed from) the
    average batch weight. The three breed columns are merged into one "breed" row."""
    import shap
    global _explainer
    _check_row(conditions)
    b = load_bundle()
    if _explainer is None:
        _explainer = shap.TreeExplainer(b["model"])
    X = _to_features(pd.DataFrame([conditions]))
    sv = _explainer.shap_values(X)
    vals = np.asarray(sv[0][0] if isinstance(sv, list) else np.asarray(sv)[0, :, 0], dtype=float)
    ev = np.ravel(_explainer.expected_value)[0]
    scale = float(b["target_scaler"].scale_[0])
    mean = float(b["target_scaler"].mean_[0])
    effects = dict(zip(b["feature_cols"], vals * scale))
    breed_effect = sum(v for k, v in effects.items() if k.startswith("breed_"))
    rows = [{"feature": f, "value": float(conditions[f]), "effect": float(effects[f])}
            for f in HARD_LIMITS]
    rows.append({"feature": "breed", "value": conditions["breed"], "effect": float(breed_effect)})
    rows.sort(key=lambda r: abs(r["effect"]), reverse=True)
    base = float(ev * scale + mean)
    return {"base": base, "prediction": base + sum(r["effect"] for r in rows), "contributions": rows}


# Conditions a rearer can realistically change, and the step sizes used when searching.
SEARCH_STEPS = {"temperature": 0.5, "humidity": 1.0, "leaf_quality": 0.5, "larval_density": 0.5}


def find_best(base, free, target="cocoon_weight", n=6000, seed=0):
    """Search for the best settings of the `free` conditions while every other condition stays as in `base`.
    Random search over the range the model was trained on, with realistic step sizes.
    Returns {"current", "best", "best_value", "current_value", "top"} where "top" is a DataFrame
    of the five best distinct settings."""
    _check_row(base)
    bad = [f for f in free if f not in SEARCH_STEPS]
    if bad:
        raise ValueError(f"Cannot search over {bad}; choose from {list(SEARCH_STEPS)}")
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame([base] * n)
    for f in free:
        lo, hi = TRAIN_RANGES[f]
        step = SEARCH_STEPS[f]
        rows[f] = np.round(rng.uniform(lo, hi, n) / step) * step
    rows = pd.concat([pd.DataFrame([base]), rows], ignore_index=True)
    out = _predict_frame(rows)
    col = f"predicted_{target}"
    current_value = float(out[col].iloc[0])
    out = out.sort_values(col, ascending=False).drop_duplicates(subset=list(free))
    top = out.head(5)[list(free) + [col]].reset_index(drop=True)
    best_row = out.iloc[0]
    return {"current": {f: base[f] for f in free}, "best": {f: float(best_row[f]) for f in free},
            "best_value": float(best_row[col]), "current_value": current_value, "top": top}


def load_results():
    """Tables saved by the notebook for the app's results tab. Looks in both model folders
    (next to this file and in the project root). Returns {} for any that are missing."""
    out = {}
    for key, name in (("comparison", "model_comparison.csv"), ("targets", "target_metrics.csv"),
                      ("learning", "learning_curve.csv")):
        for d in (HERE / "models", HERE.parent / "models"):
            f = d / name
            if f.exists():
                out[key] = pd.read_csv(f)
                break
    return out
