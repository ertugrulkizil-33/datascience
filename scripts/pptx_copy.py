"""English copy dictionary for the presentation file builder."""

FOOTER_TEXT = (
    "Diabetes 130-US Hospitals (UCI ID 296)  |  Data Science Term Project"
)
SLIDE_LABEL = "Slide"
OUT_FILENAME = "presentation.pptx"

COPY = {
    "s01_badge": "DATA SCIENCE TERM PROJECT  |  UCI ML REPOSITORY ID 296",
    "s01_title": (
        "30-Day Hospital Readmission\n"
        "Prediction in Diabetic Patients"
    ),
    "s01_subtitle": (
        "Exploratory Analysis, Zero-Leakage Preprocessing, Synthetic Data "
        "Generation & Comparative\n"
        "Evaluation of Three ML Paradigms (Perceptron, LightGBM, TabNet)"
    ),
    "s01_kpis": [
        ("101,766", "Encounters (71,518 Patients)"),
        ("42 -> 154", "Feature Transformation"),
        ("1 : 7.96", "Class Imbalance"),
        ("3 Models", "Perceptron · LightGBM · TabNet"),
    ],
    "s01_roles": [
        (
            "Ümit (Oral Presenter)",
            "Data Quality, Preprocessing & Synthetic Data (Phase 1–3)",
        ),
        (
            "Ertuğrul (Code Defense 1)",
            "Perceptron & LightGBM / Optuna Pipelines (Phase 4)",
        ),
        (
            "Yunus Emre (Code Defense 2)",
            "TabNet Architecture & Diagnostic Plots (Phase 5)",
        ),
    ],
    "s01_notes": (
        "Good morning Professor, I am Ümit. Today I will present our "
        "project predicting 30-day hospital readmission risk in diabetic "
        "patients. After the presentation, Ertuğrul and Yunus Emre will "
        "handle the live code defense."
    ),
    "s02_kicker": "Part 1 · Understanding the Data",
    "s02_title": "Dataset Selection, Clinical Source & Feature Funnel",
    "s02_card": "Problem, Source & Feature Reduction Funnel",
    "s02_bullets": [
        (
            "Clinical Problem",
            "Early 30-day readmission (<30) directly impacts patient "
            "mortality and hospital capacity costs.",
        ),
        (
            "Data Source",
            "UCI ML Repository (ID 296) — Strack et al. (2014): 101,766 "
            "encounters across 130 US hospitals (71,518 unique patients).",
        ),
        (
            "Why This Dataset?",
            "Large scale (101,766 x 50), 80.95% categorical, real "
            "missingness (6.00% NaN), and strong 1:7.96 imbalance.",
        ),
        (
            "Domain Expertise ('None' vs '?')",
            "In glucose & A1C labs, 'None' means 'test not ordered'—not "
            "missing data. Only '?' and invalid codes became NaN.",
        ),
        (
            "Column Funnel & Rubric Fit",
            "50 raw -> 47 features (-2 IDs, -1 target) -> 42 clean "
            "(-weight, -4 zero-variance) | >=20 feat, >=5% NaN, >=1:3.",
        ),
    ],
    "s02_tbl_title": (
        "Descriptive Statistics of 8 Numeric Features (n = 101,766):"
    ),
    "s02_tbl_headers": [
        "Feature",
        "Min",
        "Median",
        "Mean",
        "Raw Max",
        "Post-Clip Max",
    ],
    "s02_notes": (
        "Our dataset contains 101,766 real clinical encounters across "
        "71,518 unique patients from 130 US hospitals. From 50 raw "
        "columns, excluding 2 IDs (encounter_id, patient_nbr) and the "
        "target (readmitted) yields 47 features; dropping weight and "
        "4 zero-variance constant drug columns leaves 42 clean features."
    ),
    "s03_kicker": "Part 1 · Understanding the Data",
    "s03_title": "Initial Data Profile: Class Imbalance & Feature Audit",
    "s03_l_title": "Why We Rejected 'Accuracy'",
    "s03_l_body": (
        "88.84% of encounters are not readmitted within 30 days. A "
        "majority-class model hits 88.84% Accuracy while missing all "
        "11,357 high-risk patients! Instead, we evaluate Macro F1, "
        "Weighted F1, ROC-AUC, and PR-AUC."
    ),
    "s03_r_title": "Missingness & Zero-Variance Audit (50 -> 47 -> 42)",
    "s03_r_body": (
        "After removing 2 IDs + target (50 -> 47), we dropped weight "
        "(96.86% missing) plus 4 zero-variance constant drug columns "
        "using X_train only, leaving 42 clean features."
    ),
    "s03_notes": (
        "On the left, classes are imbalanced at 1:7.96, which makes "
        "Accuracy misleading. On the right, we clarify the exact column "
        "funnel: 50 raw columns -> 47 after excluding 2 IDs and the "
        "target -> 42 clean features after dropping weight (96.86% NaN) "
        "and 4 zero-variance constant medication columns on X_train only."
    ),
    "s04_kicker": "Part 1 · Understanding the Data",
    "s04_title": (
        "Visual EDA: Scatterplot Correlation & Clinical Risk Escalation"
    ),
    "s04_l_title": "1. Scatterplot Finding (Left Chart)",
    "s04_l_body": (
        "Longer hospital stays correlate with more meds (r = 0.47). "
        "However, positive and negative classes heavily overlap—proving "
        "that a single linear hyperplane cannot separate them cleanly."
    ),
    "s04_r_title": "2. Clinical Risk Escalation (Right Chart)",
    "s04_r_body": (
        "Readmission risk jumps from 8.4% (0 prior inpatient visits) to "
        "36.4% (5+ visits)—a 4.3x increase! Prior inpatient utilization "
        "is our strongest clinical predictor."
    ),
    "s04_notes": (
        "The scatterplot shows hospital stay length correlates with "
        "medication count (r = 0.47), yet classes overlap heavily, "
        "motivating non-linear tree and deep neural models. On the right, "
        "patients with 5+ prior inpatient visits face a 36.4% readmission "
        "rate versus 8.4% for zero prior visits."
    ),
    "s05_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s05_title": (
        "End-to-End Transformation (Before -> Action -> After) & Boxplot"
    ),
    "s05_tbl_headers": ["Stage", "Before", "Action Taken", "After"],
    "s05_tbl_rows": [
        [
            "1. Cleaning",
            "50 raw, 0 duplicates",
            "Drop weight + 4 zero-variance",
            "42 clean features",
        ],
        [
            "2. Split",
            "101,766 rows (71,518 pts)",
            "Stratified 80/20 split upfront",
            "81,412 Train / 20,354 Test",
        ],
        [
            "3. Outliers",
            "Lab max=132, Emerg max=76",
            "P01–P99 clipping (no row drop)",
            "Lab max=85, Emerg max=3",
        ],
        [
            "4. Imputation",
            "6.00% total missing (NaN)",
            "MICE (Ridge) regression fit",
            "0% missing values",
        ],
        [
            "5. Encoding",
            "42 mixed features",
            "5-Fold TargetEnc + OHE + StdScaler",
            "154 scaled features",
        ],
    ],
    "s05_leak_title": "Zero Data Leakage & Duplicate / Patient Audit",
    "s05_leak_body": (
        "• Duplicate Check: Confirmed 0 full duplicate rows and 0 "
        "duplicate encounter_id across 101,766 encounters (71,518 unique "
        "patients).\n"
        "• Zero-Leakage Fit: P01–P99 bounds, MICE, 5-Fold TargetEncoder, "
        "OneHotEncoder, StandardScaler & SMOTE fitted strictly on X_train."
    ),
    "s05_notes": (
        "On the left is our exact audit trail: we verified 0 full "
        "duplicate rows and 0 duplicate encounter_id across 101,766 "
        "encounters and 71,518 unique patients. Notice that 16,773 "
        "patients have repeat encounters under encounter-level split "
        "(future extension: StratifiedGroupKFold on patient_nbr). For "
        "42 -> 154 encoding: 5 high-cardinality features use 5-Fold "
        "TargetEncoder + StandardScaler, 29 low-cardinality use "
        "OneHotEncoder, and 8 numeric features use QuantileClipper + "
        "StandardScaler + MICE."
    ),
    "s06_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s06_title": (
        "Missing Value Imputation (missingno Pattern & MVI Benchmark)"
    ),
    "s06_tbl_headers": ["MVI Method", "RMSE", "MAE", "Decision"],
    "s06_selected": "Selected",
    "s06_baseline": "Baseline",
    "s06_l_box": (
        "Missingness Pattern (Left): Diagnosis codes (diag_1/2/3) and "
        "admission/discharge codes cluster together, confirming "
        "structured clinical reporting patterns rather than random noise."
    ),
    "s06_r_box": (
        "MICE models inter-feature relationships via Ridge regression, "
        "cutting RMSE by 15.7% vs median imputation (1.0328 -> 0.8711)."
    ),
    "s06_notes": (
        "The missingno heatmap and dendrogram show structured clinical "
        "missingness clusters. On 28,230 masked cells, MICE (Ridge) "
        "achieved 0.8711 RMSE—a 15.7% error reduction over SimpleImputer "
        "(1.0328) and outperformed KNNImputer (0.9899)."
    ),
    "s07_kicker": "Part 2 · Step-by-Step Preprocessing Pipeline",
    "s07_title": "Handling Imbalance via Synthetic Data (SMOTE vs. CTGAN)",
    "s07_l_title": "SMOTE vs. CTGAN (Training Set Only)",
    "s07_l_body": (
        "• SMOTE (2s): Preserves marginal distributions (1-KS = 0.89) "
        "and feature correlations (0.018 MAE) tightly and fast.\n"
        "• CTGAN (291s): Learns deep generative distribution without "
        "copying real rows—offering stronger patient privacy."
    ),
    "s07_r_title": "Fidelity & Utility Proof: TSTR Evaluation",
    "s07_r_body": (
        "• Training strictly on 100% synthetic data achieved 0.6639 "
        "ROC-AUC on untouched real test patients.\n"
        "• That retains 98.5% of the real-data baseline (TRTR = 0.6739), "
        "proving genuine clinical signal preservation."
    ),
    "s07_notes": (
        "We benchmarked k-NN-based SMOTE against deep CTGAN on X_train "
        "only. SMOTE excels in distribution (1-KS = 0.89) and correlation "
        "fidelity (0.018 MAE in 2s), while CTGAN offers privacy by never "
        "interpolating real rows. Under Train-on-Synthetic Test-on-Real "
        "(TSTR), synthetic training achieved 0.6639 ROC-AUC—98.5% of "
        "the 0.6739 TRTR baseline."
    ),
    "s08_kicker": "Part 3 · Algorithms & Preprocessing Impact",
    "s08_title": (
        "How Our 3 Models Work: Intuition, Strengths & Trade-offs"
    ),
    "s08_logic_lbl": "Core Mechanism",
    "s08_pros_lbl": "Strengths:",
    "s08_cons_lbl": "Limitations:",
    "s08_specs": [
        (
            "1. Perceptron (Linear Baseline)",
            "Separates patients with a single linear hyperplane. Serves "
            "as an interpretable baseline to quantify the value of "
            "non-linear modeling and feature scaling.",
            "• Trains in under 1 second.\n"
            "• With balanced class weights, catches 56.2% of returns.",
            "• Cannot capture non-linear feature interactions.\n"
            "• High false-alarm rate (39.7% FPR).",
        ),
        (
            "2. LightGBM (Optuna GBDT)",
            "Builds sequential gradient-boosted decision trees where "
            "each tree corrects prior residual errors; tuned via Optuna "
            "with 5-fold stratified CV.",
            "• Highest ROC-AUC (0.6725) and Macro F1 (0.5834).\n"
            "• Cleanly filters healthy discharges (89.1% specificity).",
            "• Conservative positive predictions (28.8% recall).\n"
            "• No sequential per-instance attention masks.",
        ),
        (
            "3. TabNet (Deep Tabular Attention)",
            "Deep tabular architecture using 3 sequential attention steps "
            "and sparsemax/entmax masks to select key clinical features "
            "per patient.",
            "• Highest sensitivity: catches 61.2% of readmissions.\n"
            "• Built-in interpretable feature attention masks.",
            "• Slower training than tree ensembles.\n"
            "• Trades higher false positives for maximum patient recall.",
        ),
    ],
    "s08_notes": (
        "Here is the intuition behind our three paradigms: Perceptron "
        "draws a fast linear boundary; LightGBM uses Optuna-tuned "
        "gradient-boosted trees for top overall ranking and F1; TabNet "
        "applies sequential attention over 3 decision steps to maximize "
        "recall while staying interpretable."
    ),
    "s09_kicker": "Part 3 · Algorithms & Preprocessing Impact",
    "s09_title": "Ablation Proof: Raw Data vs. Full Preprocessing Pipeline",
    "s09_l_title": "Impact on Perceptron (Left Chart)",
    "s09_l_body": (
        "• Raw Data: Random-coin accuracy (0.503 ROC-AUC) and only 0.6% "
        "patient recall—clinically unusable.\n"
        "• Processed Data: ROC-AUC rises to 0.620 and recall surges to "
        "56.2%—a 91x improvement!"
    ),
    "s09_r_title": "Impact on LightGBM (Right Chart)",
    "s09_r_body": (
        "• Raw Data: Misleading 0.689 AUC while predicting majority class "
        "almost everywhere—catching just 1.5% of readmitted patients.\n"
        "• Processed + Optuna: Macro F1 jumps +9.8 pts (0.583); recall "
        "rises 19x to 28.8%!"
    ),
    "s09_notes": (
        "This experiment proves why our Phase 1–2 pipeline is essential. "
        "On untouched test patients, raw Perceptron caught only 0.6% "
        "of readmissions; preprocessing boosted recall 91x to 56.2%. "
        "Raw LightGBM collapsed to 1.5% recall despite 0.689 AUC, "
        "whereas our pipeline + Optuna lifted Macro F1 by +9.8 points "
        "and raised recall 19x."
    ),
    "s10_kicker": "Part 4 · Model Evaluation & Comparison",
    "s10_title": (
        "Final Test Results (20,354 Patients) & ROC-AUC / PR-AUC Curves"
    ),
    "s10_tbl_headers": [
        "Model",
        "Macro F1",
        "Weighted F1",
        "ROC-AUC",
        "PR-AUC",
        "Recall (+)",
        "Specificity (-)",
        "Key Strength",
    ],
    "s10_models": [
        ("Perceptron (Linear Baseline)", "Fast linear reference"),
        ("LightGBM (Optuna GBDT)", "Ranking & F1 leader"),
        ("TabNet (Deep Attention)", "Patient recall leader"),
    ],
    "s10_notes": (
        "All mandatory metrics evaluated on the untouched 20,354-patient "
        "test set. On imbalanced PR-AUC (baseline 11.2%), LightGBM leads "
        "at 0.2246—nearly double random chance—while TabNet dominates "
        "clinical recall at 61.2%."
    ),
    "s11_kicker": "Part 4 · Model Evaluation & Comparison",
    "s11_title": "Error Profiles: Normalized Confusion Matrices",
    "s11_cards": [
        (
            "Perceptron (56.2% Recall)",
            "Captures over half of at-risk patients, but linear boundary "
            "causes a high 39.7% false-positive rate.",
        ),
        (
            "LightGBM (89.1% Specificity)",
            "Keeps false alarms very low (10.9%), but misses 71.2% of "
            "actual 30-day readmissions.",
        ),
        (
            "TabNet (61.2% Recall Leader)",
            "Flags 61 out of every 100 returning patients—making it the "
            "safest clinical screening gate.",
        ),
    ],
    "s11_notes": (
        "Normalized confusion matrices highlight the clinical trade-off: "
        "LightGBM preserves specificity at 89.1%, while TabNet doubles "
        "readmission detection from 28.8% to 61.2%."
    ),
    "s12_kicker": "Part 4 · Model Evaluation & Comparison",
    "s12_title": (
        "Clinical Explainability: What Drives Decisions? (TabNet vs LGBM)"
    ),
    "s12_l_title": "Cross-Model Clinical Consensus",
    "s12_l_body": (
        "Both TabNet attention masks and LightGBM feature importance "
        "rank the same clinical drivers highest: number_inpatient, "
        "discharge disposition, diagnosis codes, and lab procedure count."
    ),
    "s12_r_title": "Why This Matters",
    "s12_r_body": (
        "Two completely independent architectures (deep neural attention "
        "and gradient-boosted trees) confirm the exact Slide 4 EDA "
        "finding that prior inpatient history drives readmission risk."
    ),
    "s12_notes": (
        "Our models are not black boxes. Both TabNet attention masks "
        "and LightGBM tree splits independently prioritize "
        "number_inpatient, discharge disposition, diagnosis codes, and "
        "lab count—aligning directly with our Slide 4 EDA."
    ),
    "s13_kicker": "Part 4 · Deep Learning Training Diagnostics",
    "s13_title": "TabNet Training Dynamics: Loss Curves & Early Stopping",
    "s13_l_title": "Preventing Overfitting",
    "s13_l_body": (
        "While training loss keeps dropping on the left, validation loss "
        "bottoms out at Epoch 10 (0.6368) before rising—triggering "
        "early stopping automatically."
    ),
    "s13_r_title": "Optimal Checkpoint Selection",
    "s13_r_body": (
        "On the right, validation ROC-AUC peaks at 0.6743 at Epoch 10. "
        "Those exact best-epoch weights were restored for final testing."
    ),
    "s13_notes": (
        "We monitored TabNet training vs validation loss to prevent "
        "overfitting. Validation loss hits its minimum (0.6368) and Val "
        "AUC peaks at 0.6743 at Epoch 10, where early stopping saved "
        "our final checkpoint."
    ),
    "s14_kicker": "PART 4 · CONCLUSION & CLINICAL DEPLOYMENT",
    "s14_title": "Hospital Recommendation: Two-Stage Hybrid Screening System",
    "s14_step1_title": "Stage 1: TabNet Safety Screening (61.2% Recall)",
    "s14_step1_body": (
        "Applied to every patient before discharge to flag 61.2% of "
        "likely 30-day readmissions—prompting physicians to review "
        "medication changes and A1C follow-up."
    ),
    "s14_step2_title": "Stage 2: LightGBM Resource Triage (0.6725 AUC)",
    "s14_step2_body": (
        "Ranks flagged patients with 89.1% specificity and top PR-AUC, "
        "directing limited home-care nurses and follow-up calls to the "
        "highest-priority risk tier."
    ),
    "s14_team": [
        (
            "Ümit — Oral Presenter",
            "Data audit, MICE, SMOTE/CTGAN & presentation (Phase 1–3).",
        ),
        (
            "Ertuğrul — Code Defense 1",
            "Perceptron, LightGBM / XGBoost & Optuna pipelines (Phase 4).",
        ),
        (
            "Yunus Emre — Code Defense 2",
            "TabNet architecture, attention masks & 6 mandatory plots "
            "(Phase 5).",
        ),
    ],
    "s14_closing": (
        "Thank you for listening! Ready for your questions and live code "
        "defense.  |  Slide 14 / 14"
    ),
    "s14_notes": (
        "In summary, we recommend a two-stage clinical workflow: TabNet "
        "screens at discharge so high-risk patients are not missed, and "
        "LightGBM prioritizes limited follow-up resources. Thank you—we "
        "are ready for your questions and live code defense!"
    ),
}
