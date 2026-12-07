# Diabetes 130-US Hospitals — 30-Day Hospital Readmission Prediction

End-to-end machine learning pipeline on high-dimensional, imbalanced tabular
clinical data: thorough data quality auditing, advanced missing value imputation
(MVI), synthetic data generation (SMOTE vs. CTGAN), and a comparative study
across Perceptron, GBDT (LightGBM / XGBoost), and TabNet.

## Dataset

- **Source:** [UCI ML Repository — Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296)
- **Target:** `readmitted == '<30'` → `1`, all other encounters → `0` (binary, `1:7.96` imbalance)
- Raw data is not tracked in git; run the loader script below to download it.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m src.data_loader       # downloads data into data/raw/
python -m src.validate_constraints
```

## Directory Structure

```
data/raw/            Raw dataset (excluded from git)
data/processed/      Processed splits & model artifacts (excluded from git)
notebooks/           Phase-by-phase Jupyter notebooks
reports/figures/     Mandatory diagnostic plots & presentation charts (300 DPI)
scripts/             Asset generation & presentation build scripts
src/                 Reusable PEP-8 Python modules
```

## Team

| Member | Role |
|---|---|
| Ümit | Data Architect & Quality Specialist — Oral Presentation |
| Ertuğrul | Classical & Tree-Based Model Specialist — Live Code Defense 1 |
| Yunus Emre | TabNet & Comparative Analytics Specialist — Live Code Defense 2 |

## Progress

- [x] Phase 1 — Dataset selection & constraint validation (`notebooks/01_phase1_data_validation.ipynb`)
- [x] Phase 2 — Data quality, MVI, encoding & scaling (`notebooks/02_phase2_preprocessing_and_mvi.ipynb`)
- [x] Phase 3 — Synthetic data (SMOTE + CTGAN) & fidelity/utility tests (`notebooks/03_phase3_synthetic_data_and_quality.ipynb`)
- [x] Phase 4 — Perceptron & GBDT with Optuna (`notebooks/04_phase4_perceptron_and_gbdt.ipynb`)
- [x] Phase 5 — TabNet architecture & 6 mandatory diagnostic plots (`notebooks/05_phase5_tabnet_and_mandatory_plots.ipynb`)
- [x] Phase 6 — Final ablation metrics & presentation file (`reports/presentation.pptx`)
