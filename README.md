# CPTS 437 Heart Disease Prediction

**Multi-Region Cardiovascular Disease Prediction and Cross-Dataset Model Evaluation**

CptS 437 (Machine Learning) final project, Team 1, Washington State University.

Most published heart disease models are trained and tested on the Cleveland cohort alone, so their reported accuracy may not hold at other hospitals. This project builds supervised classifiers that predict whether a patient has heart disease from 13 routine clinical measurements. It then measures how well those models generalize to patients from geographically distinct sites, where much of the data is missing.

## Final presentation

[![CPT_S 437 final presentation video](https://img.youtube.com/vi/6c_Ta0UNl7U/hqdefault.jpg)](https://youtu.be/6c_Ta0UNl7U)

- **Video:** [CPT_S 437 Final Presentation](https://youtu.be/6c_Ta0UNl7U) on YouTube
- **Slides:** [`PPT/CptS437_Present.pptx`](PPT/CptS437_Present.pptx)
- **Final report:** [`FinalReport/Team1_Final_Report.pdf`](FinalReport/Team1_Final_Report.pdf)

## Team

| Member | Responsibility |
| --- | --- |
| Srishanth Reddy Surakanti | Exploratory data analysis, multi-center missing-data handling, preprocessing pipeline |
| Sai Gubba | Baseline models (Logistic Regression, Decision Tree) and cross-validation scaffolding |
| Anh Duong | Ensemble and tree-based models (Random Forest, XGBoost) and hyperparameter optimization |
| Danbi Kim | Cross-dataset generalization testing (LOCO evaluation), error analysis, metric visualization |

## Dataset

[UCI Machine Learning Repository – Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease). We use the standard 14-attribute processed files from four sites, 920 patients in total.

| Site | File | Patients | % with disease |
| --- | --- | --- | --- |
| Cleveland Clinic Foundation | `processed.cleveland.data` | 303 | 45.9 |
| Hungarian Institute of Cardiology, Budapest | `processed.hungarian.data` | 294 | 36.1 |
| University Hospitals, Zurich and Basel | `processed.switzerland.data` | 123 | 93.5 |
| VA Medical Center, Long Beach | `processed.va.data` | 200 | 74.5 |

Each file has a header row added for the attribute names. Missing values are marked `?`. The loader accepts either `processed.<region>.data` or `processed_<region>.data`.

### Attributes

| Attribute | Description |
| --- | --- |
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG: 0 normal, 1 ST-T wave abnormality, 2 left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment: 1 up, 2 flat, 3 down |
| `ca` | Number of major vessels (0–3) colored by fluoroscopy |
| `thal` | 3 normal, 6 fixed defect, 7 reversible defect |
| `num` | **Target:** 0 = no disease, 1–4 = increasing severity |

The primary task is binary (`num > 0`). Predicting the severity level is a secondary task.

### Data quality notes

Cleveland is nearly complete. The other three sites are not:

- `ca` is missing for 96–99% of patients outside Cleveland.
- `thal` is missing for 42–90% of patients outside Cleveland.
- Switzerland records cholesterol as `0` for every patient. The code treats a `0` in `chol` or `trestbps` as missing.
- Roughly a quarter of VA patients are missing several vitals.

## Repository structure

```
CPTS_437_Heart_Disease_Prediction/
├── README.md
├── baseline_model.py        # baseline models + cross-validation scaffolding
├── ensemble_models.py       # Random Forest + XGBoost, error analysis, feature importance
├── preprocessing_v1.py      # unified dataset, missingness summary, v1 preprocessing pipeline
├── FinalReport/
│   └── Team1_Final_Report.pdf
├── FinalVideo/
│   └── FinalVideo.md        # link to the presentation video
├── PPT/
│   └── CptS437_Present.pptx
├── data/
│   ├── processed.cleveland.data
│   ├── processed.hungarian.data
│   ├── processed.switzerland.data
│   └── processed.va.data
└── results/                 # created automatically when the scripts run
    ├── baseline_results_<tag>.csv
    ├── baseline_<tag>.png
    ├── confusion_<tag>.png
    ├── confusion_<model>_<tag>.csv
    ├── ensemble_results_<tag>.csv
    ├── all_models_results_<tag>.csv
    ├── all_models_<tag>.png
    ├── confusion_ensemble_<tag>.png
    ├── error_analysis_<tag>.csv
    ├── rf_importance_<tag>.png
    ├── missingness_by_site.csv
    └── missingness_heatmap.png
```

## Setup

Requires Python 3.9+, scikit-learn 1.2 or newer, and matplotlib 3.5 or newer.

```bash
git clone https://github.com/ragz743/CPTS_437_Heart_Disease_Prediction.git
cd CPTS_437_Heart_Disease_Prediction
pip install numpy pandas scikit-learn matplotlib xgboost
```

On macOS, XGBoost also needs the OpenMP runtime. If `import xgboost` fails with a `libomp.dylib` error, run `brew install libomp`.

## Usage

```bash
python baseline_model.py                           # binary task: disease vs. no disease
python baseline_model.py --task multiclass         # severity: num = 0–4
python baseline_model.py --drop-features ca thal   # exclude the sparsest features
python baseline_model.py --quick                   # small search grids for a fast test run
python baseline_model.py --folds 10 --jobs 4       # 10 CV folds, limit to 4 CPU cores
python ensemble_models.py                          # Random Forest + XGBoost (run baseline_model.py first for the combined chart)
python ensemble_models.py --drop-features ca thal  # same, without the sparsest features
python preprocessing_v1.py                         # missingness summary + v1 preprocessed dataset
python preprocessing_v1.py --drop ca thal          # same, dropping a fixed list instead of using the 50% cutoff
```

Paths are resolved from the script's location, so it reads `data/` and writes `results/` correctly from any working directory. A full run takes about 30–60 seconds on a multi-core laptop and a few minutes on a single core. `--quick` finishes in a few seconds.

The multiclass run prints a few scikit-learn warnings that the least populated class has fewer members than the number of folds. This is expected: some sites have only a handful of `num = 4` patients.

### Outputs

Each run writes the following to `results/`.

From `baseline_model.py`:

| File | Contents |
| --- | --- |
| `baseline_results_<tag>.csv` | Every metric for every model and evaluation setting |
| `baseline_<tag>.png` | Recall and F1 bar charts: pooled CV vs. each held-out region |
| `confusion_<tag>.png` | Heatmaps of the pooled out-of-fold confusion matrices for Logistic Regression and Decision Tree |
| `confusion_<model>_<tag>.csv` | Out-of-fold confusion matrix on the pooled data (raw counts) |

From `ensemble_models.py`:

| File | Contents |
| --- | --- |
| `ensemble_results_<tag>.csv` | Every metric for Random Forest and XGBoost in every evaluation setting |
| `all_models_results_<tag>.csv` | Baseline and ensemble results combined (only written if `baseline_results_<tag>.csv` exists) |
| `all_models_<tag>.png` | Recall and F1 bar charts for all models: pooled CV vs. each held-out region |
| `confusion_ensemble_<tag>.png` | Heatmaps of the pooled out-of-fold confusion matrices for Random Forest and XGBoost |
| `confusion_<model>_<tag>.csv` | Out-of-fold confusion matrix on the pooled data (raw counts) |
| `error_analysis_<tag>.csv` | Per-region counts, miss rate and false-alarm rate (binary task only) |
| `rf_importance_<tag>.png` | Top 15 Random Forest feature importances, fit on the pooled data |

`<tag>` is the task name plus any dropped features (for example `binary_no_ca_thal`), so different runs don't overwrite each other. The two model scripts also print each results table and the tuned hyperparameters to the console.

From `preprocessing_v1.py`:

| File | Contents |
| --- | --- |
| `missingness_by_site.csv` | Percent missing for each feature at each site and pooled |
| `missingness_heatmap.png` | Heatmap of the same table |
| `preprocessed_v1.csv` | The v1-preprocessed dataset, fit on all rows, for exploration only (not committed) |

### Reusing the evaluation code

Other models can plug into the same evaluation by importing from `baseline_model.py`:

```python
from baseline_model import (
    load_all_regions,
    make_target,
    build_preprocessor,
    get_scoring,
    run_within_region,
    run_pooled,
    run_loco,
    run_train_one_test_others,
)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

df = load_all_regions()
y = make_target(df, "binary")
models = {
    "Random Forest": Pipeline(
        [
            ("prep", build_preprocessor(scale=False)),
            ("model", RandomForestClassifier(random_state=42)),
        ]
    )
}
rows = run_loco(df, y, models, get_scoring("binary"))
```

### Preprocessing v1

`preprocessing_v1.py` offers an alternative preprocessing pipeline, `build_v1_preprocessor()`, that drops sparse features instead of imputing them:

1. Drop every feature missing in more than 50% of the training rows (`threshold`), or exactly the features in a fixed `drop` list.
2. Continuous features: median imputation, then standardization.
3. Binary features (`sex`, `fbs`, `exang`): most-frequent imputation, then standardization.
4. Categorical features (`cp`, `restecg`, `slope`, `thal`): most-frequent imputation, then one-hot encoding.

The drop list is learned in `fit()`, so it can be used inside cross-validation the same way as `build_preprocessor`:

```python
from preprocessing_v1 import build_v1_preprocessor

model = Pipeline(
    [
        ("prep", build_v1_preprocessor(drop=["ca", "thal"])),
        ("model", LogisticRegression(max_iter=1000)),
    ]
)
```

Features close to the cutoff can be kept in some splits and dropped in others. With the 50% default, `thal` is kept in two of the four LOCO splits (Hungary or VA held out) and dropped in the rest. `slope` is missing in 50.1% of the training rows when Cleveland is held out, so it is dropped in that split only. Pass a fixed `drop` list when comparing results across splits.

`preprocess_all()` fits the pipeline on every row and is meant only for exploring the data. Don't use its output to evaluate models, since the test rows would influence the imputation and scaling.

## Methodology

**Preprocessing.** All preprocessing runs inside a scikit-learn `Pipeline` and is refit on each training split, so no information leaks from test data. The steps are:

- Median imputation for numeric features, with a flag column marking which values were missing.
- Most-frequent imputation for binary and categorical features.
- One-hot encoding for categorical features.
- Standardization for Logistic Regression only.

**Models.**

- **Majority class:** always predicts the most common training label. Any real model should beat it.
- **Logistic Regression:** tuned over regularization strength `C` and class weighting.
- **Decision Tree:** tuned over depth, minimum leaf size, and split criterion.

Hyperparameters are chosen with an inner `GridSearchCV` inside each outer training split (nested cross-validation), optimizing macro F1. Test folds never influence model selection.

**Evaluation settings.**

1. **Within-region:** stratified 5-fold CV inside each site.
2. **Pooled:** stratified 5-fold CV on all sites combined.
3. **Leave-one-cohort-out (LOCO):** train on three sites, test on the fourth.
4. **Cleveland only:** train on Cleveland and test on each other site, mirroring how most published models are built.

**Metrics.** Accuracy, precision, recall, F1 and ROC-AUC for the binary task. Macro-averaged precision, recall and F1 for the multiclass task. Recall (sensitivity) is prioritized because a missed diagnosis is costlier than a false alarm.

## Baseline results

From a full run (`python baseline_model.py`, 5 outer and 5 inner folds, seed 42). The complete tables are in `results/baseline_results_<tag>.csv`.

### Pooled 5-fold CV (binary)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Majority class | 0.553 | 0.553 | 1.000 | 0.712 | 0.500 |
| Logistic Regression | 0.811 | 0.828 | 0.829 | 0.828 | 0.897 |
| Decision Tree | 0.746 | 0.761 | 0.790 | 0.774 | 0.811 |

### Leave-one-cohort-out (binary, F1 / recall)

| Held-out site | Logistic Regression | Decision Tree |
| --- | --- | --- |
| Cleveland | 0.588 / 0.432 | 0.676 / 0.719 |
| Hungary | 0.756 / 0.802 | 0.674 / 0.849 |
| Switzerland | 0.833 / 0.739 | 0.835 / 0.748 |
| VA Long Beach | 0.828 / 0.839 | 0.710 / 0.624 |

![Pooled CV vs. leave-one-cohort-out](results/baseline_binary.png)

### Confusion matrices (pooled, out-of-fold)

Each cell shows the patient count and its share of the true class. Logistic Regression misses 87 of 509 patients with heart disease (17%), and the Decision Tree misses 107 (21%).

![Binary confusion matrices](results/confusion_binary.png)

On the multiclass task, both models separate `num = 0` from disease reasonably well but confuse the severity levels 1–4 with each other (macro F1 0.37 for Logistic Regression, 0.36 for the Decision Tree).

![Multiclass confusion matrices](results/confusion_multiclass.png)

### Key findings

- **Pooled CV is optimistic.** Logistic Regression reaches 0.83 F1 when patients from every site are mixed into each fold, but recall falls to 0.43 when Cleveland is held out.
- **Cleveland-only models transfer poorly.** Trained on Cleveland alone, Logistic Regression detects only 40–49% of disease cases at the other three sites, and the Decision Tree as little as 23% (VA Long Beach).
- **Dropping `ca` and `thal` helps transfer.** With those features excluded (`--drop-features ca thal`), pooled F1 drops slightly (0.828 → 0.815) but LOCO F1 on Cleveland rises from 0.588 to 0.743, since the model can no longer lean on features that are almost always missing at the other sites.
- **Switzerland is hard to judge.** 93.5% of its patients have heart disease, so the majority-class baseline scores 0.966 F1 within that site.

## Ensemble model results

`ensemble_models.py` adds a Random Forest and XGBoost, tuned with the same nested CV (inner `GridSearchCV`, macro F1) and evaluated in the same four settings. It also writes a per-region error analysis (`error_analysis_<tag>.csv`), a combined chart of all models (`all_models_<tag>.png`), confusion matrices (`confusion_ensemble_<tag>.png`) and Random Forest feature importances (`rf_importance_<tag>.png`).

### Pooled 5-fold CV (binary)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.811 | 0.828 | 0.829 | 0.828 | 0.897 |
| Decision Tree | 0.746 | 0.761 | 0.790 | 0.774 | 0.811 |
| Random Forest | 0.813 | 0.815 | 0.857 | 0.835 | 0.890 |
| XGBoost | 0.820 | 0.822 | 0.861 | 0.840 | 0.892 |

### Leave-one-cohort-out (binary, F1 / recall)

| Held-out site | Logistic Regression | Decision Tree | Random Forest | XGBoost |
| --- | --- | --- | --- | --- |
| Cleveland | 0.588 / 0.432 | 0.676 / 0.719 | 0.758 / 0.835 | 0.751 / 0.748 |
| Hungary | 0.756 / 0.802 | 0.674 / 0.849 | 0.695 / 0.858 | 0.722 / 0.858 |
| Switzerland | 0.833 / 0.739 | 0.835 / 0.748 | 0.832 / 0.730 | 0.820 / 0.713 |
| VA Long Beach | 0.828 / 0.839 | 0.710 / 0.624 | 0.786 / 0.738 | 0.792 / 0.752 |

![All models: pooled CV vs. leave-one-cohort-out](results/all_models_binary.png)

### Ensemble findings

- Both ensembles edge out Logistic Regression on pooled F1 and recall (0.84 vs. 0.83 F1), and are much more stable when Cleveland is held out (recall 0.75-0.84 vs. 0.43).
- LOCO gains are not uniform: Logistic Regression is still best on VA Long Beach, so no single model wins at every site.
- Pooled out-of-fold errors: Random Forest misses 73 of 509 disease cases and XGBoost 71 (about 14%), compared with 87 for Logistic Regression.
- Error analysis shows the false-alarm rate is high at Switzerland (50%) and VA (69%) because those sites have very few healthy patients; Cleveland and Hungary carry most of the missed diagnoses (17-25% miss rate).
- Dropping `ca` and `thal` (`--drop-features ca thal`) lowers pooled F1 slightly (0.834 / 0.829) but helps transfer: Cleveland-only ensembles reach 0.76-0.84 F1 on the other sites instead of 0.56-0.63.

