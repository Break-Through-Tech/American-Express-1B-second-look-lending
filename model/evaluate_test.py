"""
evaluate_test.py

One-time final evaluation of the frozen LightGBM bundle on the held-out
test set (weeks 92-107), scored against solution.csv. Also scores the
validation weeks (80-91) with the same bundle so the results sit side by side.

Run ONCE! 
Do NOT change the model after seeing these results!
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT / "data"))

import load_data  # noqa: E402

BUNDLE_PATH = REPO_ROOT / "app" / "models" / "lightgbm.joblib"
SOLUTION_PATH = load_data.DATA_DIR / "solution.csv"
VALIDATION_START_WEEK = 80

# Cost model: repaid earns $2,000, default loses $8,000 -> approve if PD < 20%.
GAIN_ON_REPAID = 2_000
LOSS_ON_DEFAULT = 8_000
THRESHOLD = GAIN_ON_REPAID / (GAIN_ON_REPAID + LOSS_ON_DEFAULT)


# Ranking, calibration and decision metrics for one dataset.
def score(df, y, pd_):
    thin = df["is_thin_file"].to_numpy(dtype=bool)
    approve = pd_ < THRESHOLD
    profit = np.where(approve, np.where(y == 0, GAIN_ON_REPAID, -LOSS_ON_DEFAULT), 0)

    m = {
        "rows": len(y),
        "AUC (all)": roc_auc_score(y, pd_),
        "Brier": brier_score_loss(y, pd_),
        "Approval rate (all)": approve.mean(),
        "Profit per applicant ($)": profit.mean(),
    }
    good_approval = {}
    for flag, seg in [(False, "established"), (True, "thin-file")]:
        s = thin == flag
        m[f"AUC ({seg})"] = roc_auc_score(y[s], pd_[s])
        m[f"Mean PD ({seg})"] = pd_[s].mean()
        m[f"Actual default ({seg})"] = y[s].mean()
        m[f"Approval rate ({seg})"] = approve[s].mean()
        # Approval rate among applicants who actually repaid.
        good_approval[seg] = approve[s & (y == 0)].mean()
        m[f"Good-applicant approval ({seg})"] = good_approval[seg]

    m["Inclusion gap (pts)"] = (good_approval["established"] - good_approval["thin-file"]) * 100
    return m


def main():
    bundle = joblib.load(BUNDLE_PATH)
    prep, model = bundle["preprocessor"], bundle["model"]

    # Validation: the same weeks used during model selection.
    train = load_data.load_or_build_dataset("train")
    val = train[train["WEEK_NUM"] >= VALIDATION_START_WEEK]
    del train
    val_pd = model.predict_proba(prep.transform(val))[:, 1]
    val_metrics = score(val, val["target"].to_numpy(), val_pd)

    # Test: attach the true outcomes from solution.csv by case_id.
    test = load_data.load_or_build_dataset("test")
    solution = pd.read_csv(SOLUTION_PATH)
    test = test.merge(solution[["case_id", "target"]], on="case_id",
                      how="inner", validate="one_to_one")
    assert len(test) == 200_000, f"Expected 200,000 test rows, got {len(test)}"
    print(f"Test weeks: {test['WEEK_NUM'].min()}-{test['WEEK_NUM'].max()}")

    test_pd = model.predict_proba(prep.transform(test))[:, 1]
    test_metrics = score(test, test["target"].to_numpy(), test_pd)

    table = pd.DataFrame({"Validation (wk 80-91)": val_metrics,
                          "Test (wk 92-107)": test_metrics})
    pd.set_option("display.float_format", "{:.4f}".format)
    print(table)


if __name__ == "__main__":
    main()
