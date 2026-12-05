"""
train_models.py

Trains the five comparison models on the shared pipeline and saves each as
an app bundle ({"preprocessor", "model"}) in app/models/, plus metrics.json
for the app's comparison table. Same split, features and settings as
notebooks/model_comparison, except Random Forest's min_samples_leaf (200 vs 50)
to keep its file small enough for GitHub.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT / "data"))
import load_data  # noqa: E402
import preprocessor  # noqa: E402

VALIDATION_START_WEEK = 80
MODELS_DIR = REPO_ROOT / "app" / "models"


# The five models, in display order. Settings match the comparison notebook.
def make_models():
    return {
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6, tree_method="hist",
            eval_metric="logloss", random_state=42, n_jobs=-1),
        "CatBoost": CatBoostClassifier(
            iterations=200, learning_rate=0.05, depth=6, random_seed=42,
            thread_count=-1, verbose=0, allow_writing_files=False),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=200, max_samples=0.3, max_features="sqrt",
            random_state=42, n_jobs=-1),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }


def evaluate(y, val_pd, thin):
    row = {
        "auc": roc_auc_score(y, val_pd),
        "brier": brier_score_loss(y, val_pd),
        "log_loss": log_loss(y, val_pd),
    }
    for flag, seg in [(False, "est"), (True, "thin")]:
        m = thin == flag
        row[f"auc_{seg}"] = roc_auc_score(y[m], val_pd[m])
        row[f"mean_pd_{seg}"] = val_pd[m].mean()
        row[f"actual_{seg}"] = y[m].mean()
    return {k: round(float(v), 4) for k, v in row.items()}


def main():
    train = load_data.load_or_build_dataset("train")
    fit_df = train[train["WEEK_NUM"] < VALIDATION_START_WEEK]
    val_df = train[train["WEEK_NUM"] >= VALIDATION_START_WEEK]

    prep = preprocessor.LoanPreprocessor().fit(fit_df)
    X_fit, X_val = prep.transform(fit_df), prep.transform(val_df)
    y_fit, y_val = fit_df["target"].to_numpy(), val_df["target"].to_numpy()
    thin_val = val_df["is_thin_file"].to_numpy()
    del train, fit_df, val_df

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = []

    for name, model in make_models().items():
        start = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_seconds = time.perf_counter() - start

        row = {"model": name, **evaluate(y_val, model.predict_proba(X_val)[:, 1], thin_val)}
        row["fit_seconds"] = round(fit_seconds, 1)

        # Each file is a complete app bundle: preprocessor + model.
        file_name = name.lower().replace(" ", "_") + ".joblib"
        path = MODELS_DIR / file_name
        joblib.dump({"preprocessor": prep, "model": model}, path, compress=3)
        row["file"] = file_name
        metrics.append(row)

        size_mb = path.stat().st_size / 1024**2
        print(f"{name:<20} AUC {row['auc']:.4f}   {fit_seconds:5.1f}s   {size_mb:6.1f} MB")

    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved {len(metrics)} bundles + metrics.json to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
