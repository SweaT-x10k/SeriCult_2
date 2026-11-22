"""Rebuild the saved model from data/cocoon_dataset.csv.

Use this when the model file is missing (for example after cloning the repo from GitHub,
where the large model file is not stored):

    python sericult_app/train.py

It follows the notebook's pipeline: one-hot encode breed, 80/20 split (random state 42),
fit the scaler on the training rows only, train the tuned multi-output random forest and
save everything the app needs. The data file itself is created by the notebook.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA_PATH = HERE.parent / "data" / "cocoon_dataset.csv"
OUT_DIR = HERE / "models"

NUMERIC_COLS = ["temperature", "humidity", "leaf_quality", "feeding_frequency", "larval_density", "instar_duration"]
FEATURE_COLS = NUMERIC_COLS + ["breed_bivoltine", "breed_hybrid", "breed_multivoltine"]
TARGETS = ["cocoon_weight", "shell_ratio", "filament_length"]
# Settings chosen by the notebook's 5-fold grid search.
BEST_PARAMS = {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1}


def train(data_path=DATA_PATH, out_dir=OUT_DIR, verbose=True):
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} not found. Run the notebook first to create the dataset.")
    df = pd.read_csv(data_path)
    enc = pd.get_dummies(df, columns=["breed"])
    X = enc[FEATURE_COLS].astype(float)
    Y = enc[TARGETS]

    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
    Ym_train, Ym_test = Y.loc[X_train.index], Y.loc[X_test.index]

    scaler = StandardScaler()                      # fitted on training rows only, so no test information leaks in
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    ysc = StandardScaler().fit(Ym_train)           # put the three targets on one scale
    model = RandomForestRegressor(**BEST_PARAMS, random_state=42, n_jobs=-1)
    model.fit(X_train, ysc.transform(Ym_train))
    pred = ysc.inverse_transform(model.predict(X_test))

    resid = Ym_test.to_numpy() - pred
    residual_q = {t: (float(np.percentile(resid[:, i], 10)), float(np.percentile(resid[:, i], 90)))
                  for i, t in enumerate(TARGETS)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "target_scaler": ysc, "feature_scaler": scaler,
                 "numeric_cols": NUMERIC_COLS, "feature_cols": FEATURE_COLS,
                 "targets": TARGETS, "residual_q": residual_q},
                out_dir / "sericult_bundle.joblib", compress=3)
    if verbose:
        for i, t in enumerate(TARGETS):
            print(f"{t}: test R2 {r2_score(Ym_test[t], pred[:, i]):.4f}, MAE {mean_absolute_error(Ym_test[t], pred[:, i]):.4f}")
        print(f"Saved {out_dir / 'sericult_bundle.joblib'}")
    return out_dir / "sericult_bundle.joblib"


if __name__ == "__main__":
    train()
