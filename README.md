# Second-Look Lending: Fair, Profit-Aware Credit Decisions with Machine Learning

**Break Through Tech AI Studio, Fall 2026 · Challenge Project with American Express (Team 1B)**

We use machine learning to predict each loan applicant's risk of default and turn that prediction into a profitable approve-or-deny decision that gives applicants with little or no credit history ("thin-file" applicants) a fair chance.

**Live demo:** [btt-amex-1b-sample-model-01.streamlit.app](https://btt-amex-1b-sample-model-01.streamlit.app/)

---

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Christopher Chow | @CC-001-CC    | Data Squashing, Model Training                                           |
| James Shaw       | @jimxshaw     | Data Squashing, Data pipeline integration, Streamlit App deployment      |
| Lauren Kim       | @laurenyk     | EDA, Data Cleaning, Documentation                                        |
| Nitya Konduru    | @nityak8      | Data Preprocessing, Data Cleaning                                        |
| Kelly Garcia     | @kelly2377    | Data Exploration, Data Cleaning, Model Training                          |
| Angela Mashuryan | @angelam118   | Data Exploration, Model Building                                         |
| Samiha Haque     | @samiha3231   | Data Exploration, Feature Engineering, EDA, Model Training               |

**Challenge Advisor:** Saurabh Gupta (American Express) · **AI Studio Coach:** Swagath Babu

---

## 🎯 Project Highlights

- Built an end-to-end pipeline that turns **10 linked tables (1.2M loans)** into one model-ready row per applicant with about **100 engineered features**.
- Trained and compared **five models** (Logistic Regression, Random Forest, LightGBM, XGBoost, CatBoost) on identical data and scoring. **All five beat the 0.75 AUC target.**
- Selected **LightGBM**, which scored **0.768 AUC on the held-out test set**, matching its validation score on later, unseen weeks.
- Found that every model **overestimates thin-file risk** (25.3% predicted vs. 17.8% actual on test), creating a **33-point approval gap** between creditworthy established and thin-file applicants.
- Deployed an interactive **Streamlit app** that shows predicted risk, the profit-based decision, and how a segment-aware cutoff changes outcomes.

---

## 👩🏽‍💻 Setup and Installation

### Repository structure

```
.
├── app/                      # Streamlit application (deployed)
│   ├── app.py                #   the web app
│   ├── models/               #   5 trained model bundles + metrics.json
│   ├── personas.json         #   example applicants (built from group medians)
│   └── requirements.txt      #   app-only dependencies
├── data/                     # Shared pipeline code (no data files)
│   ├── load_data.py          #   load, aggregate and join the raw tables; cache to parquet
│   ├── features.py           #   fixed feature engineering steps
│   └── preprocessor.py       #   fitted preprocessing (winsorize, encode, impute)
├── model/                    # Training and evaluation scripts
│   ├── train_models.py       #   train all 5 models, save app bundles
│   ├── evaluate_test.py      #   one-time final evaluation on the test set
│   └── make_personas.py      #   build the app's example applicants
├── notebooks/                # EDA, preprocessing and model-comparison notebooks
├── docs/images/              # Figures used in this README
├── requirements.txt          # Full project dependencies
└── README.md
```

> The dataset is **not** stored in this repository. It was provided by American Express to program participants.

### Option A: Run the Streamlit app locally (no dataset needed)

The trained models are committed in `app/models/`, so the app runs without the raw data.

```bash
# 1. Clone the repository
git clone <repo-url>
cd <repo-folder>

# 2. Create and activate a virtual environment (Python 3.12+)
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the app's dependencies
pip install -r app/requirements.txt

# 4. Launch the app
streamlit run app/app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). Pick a model and an example applicant in the app, edit income, loan amount or payment, and adjust the cutoff sliders in the sidebar.

> **WSL users:** add `--server.headless true` to skip Streamlit's attempt to open a browser, then open the URL in your Windows browser.

### Option B: Rebuild the full pipeline (dataset required)

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. Point the code at your local copy of the dataset.
#    Create a .env file in the repo root (it is git-ignored):
echo "DATA_DIR=/path/to/your/data/folder" > .env
```

`DATA_DIR` must contain the unzipped dataset in this layout:

```
DATA_DIR/
├── csv_files/
│   ├── train/    # train_base.csv, train_static_0_0.csv, ...
│   └── test/     # test_base.csv, test_static_0_0.csv, ...
└── solution.csv  # test-set answer key (used only for the final evaluation)
```

```bash
# 3. Build the merged train/test tables (~3-5 min first run; cached to DATA_DIR/cache/)
python data/load_data.py

# 4. Train all five models and write the app bundles to app/models/
python model/train_models.py

# 5. (Optional) Rebuild the app's example applicants
python model/make_personas.py

# 6. Final, one-time evaluation of LightGBM on the held-out test set
python model/evaluate_test.py
```

> **Memory:** the pipeline holds several 1M-row tables at once. On WSL, give it at least 12 GB via `%UserProfile%\.wslconfig` (`[wsl2]` → `memory=12GB`, `swap=8GB`).

---

## 🏗️ Project Overview

**The problem.** When someone applies for a loan, the lender must estimate whether they will repay. The strongest evidence is credit history. Applicants who are new to credit (young adults, recent immigrants) have little or none, so lenders tend to play it safe and deny them, even though many would repay.

**Objective.** Using synthetic consumer-loan data from American Express, we:

1. **Predict** each applicant's probability of default (PD), a binary classification task.
2. **Decide** approve or deny using the lender's economics: a repaid loan earns **+$2,000** and a default loses **−$8,000**, so approving is profitable only when **PD < 20%**.
3. **Measure fairness** with the **inclusion gap**: the difference in approval rates between established and thin-file applicants *who actually repaid*.

**Scope.** One combined model for all applicants (per our coach's guidance), evaluated separately for the thin-file and established segments.

**Business relevance.**
- **Revenue:** every creditworthy applicant who is turned away is a lost customer.
- **Market reach:** applicants new to credit are hard for any lender to price; serving them well is a competitive advantage.
- **Profit protection:** decisions follow the actual cost of defaults, so more approvals don't mean more losses.
- **Fair lending:** decisions based on calibrated risk, not missing history, support regulatory and reputational goals.

---

## 📊 Data Exploration

### Dataset

A synthetic stand-in for the Kaggle *Home Credit – Credit Risk Model Stability* data, provided by American Express.

| Split | Loans | Weeks | Target |
|---|---|---|---|
| Train | 1,000,000 | 0–91 | Included (`target`: 1 = default) |
| Test | 200,000 | 92–107 | Withheld (in `solution.csv`) |

The data is **relational**: 10 tables linked by `case_id`.

| Table | Depth | Rows per loan | Contents |
|---|---|---|---|
| `base` | 0 | 1 | Loan ID, decision date, week, target |
| `static_0` | 0 | 1 | Applicant snapshot: income, credit amount, annuity, birth date |
| `static_cb_0` | 0 | 0–1 | Credit-bureau summary (absent for thin-file applicants) |
| `person_1` | 1 | 1–2 | Applicant and co-applicant records |
| `applprev_1` | 1 | 0–4 | Previous applications to this lender |
| `tax_registry_a_1` | 1 | 0–3 | Declared income records |
| `credit_bureau_a_1` | 1 | 0–8 | Past credit contracts (empty for thin-file) |
| `credit_bureau_a_2` | 2 | 0–n | Monthly payment records within each contract |

Column suffixes encode type: `A` amount, `P` days past due, `D` date, `M` masked category, `L`/`T` other transforms.

### Preprocessing and assumptions

- **Aggregation:** depth-1 and depth-2 tables were collapsed to one row per loan (count, sum, mean, min, max, std, rates) before joining, so no join multiplies rows. `credit_bureau_a_2` was aggregated in two steps (payment → contract → applicant) with weighted means.
- **Thin-file flag:** an applicant is thin-file if they have **zero rows** in `credit_bureau_a_1`. This is exactly **29.98%** of train and **30.0%** of test.
- **Feature engineering:** affordability ratios (credit/income, annuity/income), credit behavior (late-contract rate, overdue share), age, recency of prior applications, and "missing information" flags.
- **Cleaning, fitted on training weeks only:** amounts winsorized at the 1st/99th percentiles; masked categories one-hot encoded; missing values filled by rule (counts → 0, standard deviations with fewer than 2 records → 0, everything else → training median).
- **Excluded features:** `case_id`, `WEEK_NUM` and `MONTH` (time signals that don't generalize to future applicants) and **marital status** (removed under a fair-lending screen).
- **Split:** time-based, never random. Weeks 0–79 to fit, weeks 80–91 to validate, and the test set (92–107) touched once at the end.

### EDA insights

**Missingness is structured and not random.** Bureau-derived features are missing for roughly 30% of applicants, the same group with no bureau history. Missing values therefore carry signal, which is why we added explicit missing-indicator features instead of treating gaps as noise.

**Thin-file risk falls over time; established risk stays flat.** Thin-file applicants defaulted 26.5% of the time in the training weeks but only 17.8% in the test weeks, dropping *below* the 20% approval cutoff. A model trained on older weeks learns an outdated, overly pessimistic view of these applicants. This drift is the root cause of the approval gap.

Other findings:
- **Target balance:** 19.2% of training loans defaulted (16.4% established, 26.5% thin-file in the fit weeks).
- **Redundant pairs:** several features were perfectly correlated (e.g. `has_tax` and `missing_tax_history`); tree models handle this, and Logistic Regression's default regularization keeps it stable.

---

## 🧠 Model Development

### Approach

| Stage | What we did |
|---|---|
| Pipeline | `load_data.py` → `features.py` → `LoanPreprocessor`, shared by training, notebooks and the app |
| Models | Logistic Regression (required baseline), Random Forest, LightGBM, XGBoost, CatBoost |
| Training | All models fit on weeks 0–79 using the same 101 features |
| Validation | Weeks 80–91: AUC overall and per segment, Brier score, log loss, mean predicted PD vs. actual |
| Testing | LightGBM scored once on weeks 92–107 with `solution.csv`, after the model was frozen |

Key settings: boosters use 200 trees at a 0.05 learning rate; Random Forest uses 200 trees with `min_samples_leaf=200` and 30% row sampling; Logistic Regression is preceded by a `StandardScaler`.

### Why these methods

- **Gradient-boosted trees** (LightGBM, XGBoost, CatBoost) are the standard strongest choice for tabular data, capture non-linear patterns, and handle mixed feature types well.
- **Logistic Regression** is the interpretable baseline required by the sponsor, and it shows how much the more complex models actually add.
- **Random Forest** offers a non-boosted ensemble for comparison.
- **AUC** measures how well a model ranks risky applicants above safe ones; **calibration metrics** (Brier, mean PD vs. actual) matter because the 20% decision rule uses the predicted probability itself.
- **A time-based split** mirrors real lending, where a model built on the past makes decisions about the future.
- **LightGBM was selected** for the top validation AUC, fast training (~13 seconds), and native handling of missing values.

### Code highlights

| File | Key functions | What it does |
|---|---|---|
| `data/load_data.py` | `load_or_build_dataset(split)` | Loads, concatenates, aggregates and joins all tables for `train` or `test`; caches the result as parquet |
| | `aggregate_credit_bureau_a_1()`, `aggregate_credit_bureau_a_2_to_contract/_to_case()` | Collapse multi-row bureau tables to one row per loan |
| | `build_thin_file_flag()` | Flags applicants with no bureau records |
| `data/features.py` | `build_features(df)` | Adds ratios, coverage flags, behavior rates, age, recency and missing indicators |
| `data/preprocessor.py` | `LoanPreprocessor.fit()` / `.transform()` | Learns winsor caps, categories and medians from training rows; applies them identically to any data, including a single app applicant |
| `model/train_models.py` | `make_models()`, `evaluate()` | Trains all five models and saves each with its preprocessor as an app bundle |
| `model/evaluate_test.py` | `score()` | Final test evaluation: AUC, calibration, profit, approval rates and inclusion gap |
| `model/make_personas.py` | `summarize()` | Builds example applicants from medians of groups of 70k+ applicants (no real records) |
| `app/app.py` | Streamlit app | Model and applicant picker, live PD, approve/deny decision, cutoff sliders, model comparison table |

---

## 📈 Results & Key Findings

### Model comparison (validation, weeks 80–91)

| Model | AUC | AUC (established) | AUC (thin-file) | Brier ↓ | Thin-file mean PD (actual 19.8%) | Fit time |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.7679** | **0.7941** | 0.7064 | **0.1226** | 25.4% | 13 s |
| XGBoost | 0.7676 | 0.7937 | 0.7063 | 0.1227 | 25.4% | 8 s |
| CatBoost | 0.7671 | 0.7926 | 0.7069 | 0.1227 | 25.5% | 11 s |
| Random Forest | 0.7649 | 0.7910 | 0.7066 | 0.1232 | 25.9% | 55 s |
| Logistic Regression (baseline) | 0.7597 | 0.7856 | **0.7080** | 0.1242 | 26.2% | 9 s |

All five models beat the Challenge Advisor's **0.75 AUC** target. The best model improves on the Logistic Regression baseline by **0.008 AUC**.

### Final results: LightGBM on the held-out test set

| Metric | Validation (wk 80–91) | Test (wk 92–107) |
|---|---|---|
| AUC (all) | 0.768 | **0.768** |
| AUC: established / thin-file | 0.794 / 0.706 | 0.795 / 0.714 |
| Mean predicted PD vs. actual: established | 16.4% vs. 16.3% | 16.5% vs. 16.3% |
| Mean predicted PD vs. actual: thin-file | 25.4% vs. 19.8% | **25.3% vs. 17.8%** |
| Approval rate of applicants who repaid: established / thin-file | 78% / 45% | 78% / 45% |
| **Inclusion gap** | 33 pts | **33 pts** |
| Approval rate (all) | 61.7% | 61.9% |
| Profit per applicant at the 20% cutoff | $726 | $743 |

**Key findings**
1. **The model generalizes:** test AUC equals validation AUC on later, unseen weeks.
2. **Established applicants are priced accurately:** predicted and actual default rates match within 0.2 points.
3. **Thin-file risk is overestimated by 7.5 points on test**, up from 5.6 on validation, because thin-file risk keeps falling while the model's estimate stays fixed.
4. **The result is a 33-point inclusion gap:** more than half of creditworthy thin-file applicants are denied, even though the average thin-file applicant (17.8% default) is below the 20% cutoff.

---

## 💬 Discussion and Reflection

**What worked**
- **A single shared pipeline.** Moving notebook logic into `features.py` and `preprocessor.py` and verifying it matched the notebooks column for column, made training, evaluation and the app consistent and prevented training/serving skew.
- **A strict time-based split and a frozen test run** gave honest results: the test score matched validation so our numbers can be trusted.
- **Segment-level evaluation** revealed the thin-file problem that overall AUC alone would have hidden.

**What didn't**
- **Algorithm choice barely mattered.** All five models landed within 0.008 AUC, and teammates' experiments with more iterations and an MLP also topped out near 0.77. The synthetic data was generated from a single hidden creditworthiness score, which limits how much any model can extract. A real-world data may separate the algorithms more.
- **Better ranking didn't fix fairness.** Thin-file AUC is reasonable (0.714 on test) but the risk *level* is too high. No algorithm corrected this because the cause is drift in the data over time, not model capacity.

**Why it matters**
Accuracy and fairness are different questions. A model can rank applicants well and still deny creditworthy newcomers if its probability estimates are stale and in lending those probabilities directly drive decisions.

**Bugs we found and fixed along the way:** a feature/target index misalignment that made EDA correlations meaningless, winsorization applied to training but not validation data and the inclusion of marital status as a feature.

---

## 🚀 Next Steps

- **Per-segment calibration:** keep the trained model and learn a correction mapping (Platt scaling or isotonic regression) for each segment on the most recent weeks, so thin-file PDs match observed default rates. This targets the inclusion gap without changing AUC.
- **Policy evaluation:** measure profit and the inclusion gap after calibration, and report the deck's **Inclusive Profit Score** (profit minus a penalty on the gap).
- **Monitoring and recalibration:** track predicted vs. actual default by segment over time and recalibrate on new data as risk drifts.
- **Model refinement:** tune LightGBM with early stopping and more iterations, and compare against the team's individual model experiments on the same split and scoring.
- **App improvements:** show calibrated and uncalibrated PDs side by side, and add a portfolio-level view of approval rates and profit.

---

## 📝 License

This project was completed for educational purposes as part of the Break Through Tech AI Program in collaboration with American Express. The dataset is synthetic, was provided by American Express to program participants and is **not** included in this repository. The code is not currently licensed for reuse. Please contact the team before using it.

---

## 🙏 Acknowledgements

Thank you to our Challenge Advisor at **American Express**, our AI Studio coach and the **Break Through Tech AI** team for their guidance and support throughout the Fall 2026 AI Studio.
