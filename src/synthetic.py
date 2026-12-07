"""Phase 3: Dual-technique synthetic data generation (SMOTE vs. CTGAN),
statistical fidelity measurement (KS Test, Wasserstein Distance, Correlation
Delta), and ML utility evaluation (TSTR vs. TRTR).

Specification mapping (Section 2.4, Section 3 - Student 1, Rubrics 2 & 4):
- Two distinct synthetic generators: imblearn (SMOTE) and sdv (CTGAN)
- Statistical fidelity: Kolmogorov-Smirnov test, Wasserstein distance,
  and |Corr_Real - Corr_Synthetic| structural difference summary
- ML utility evaluation: TSTR vs. TRTR (plus 1:1 balanced training sets)
- Metric rule: Accuracy is STRICTLY excluded; only Macro F1, Weighted F1,
  ROC-AUC, and PR-AUC are reported.
"""

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp, wasserstein_distance
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from src import config
from src import preprocessing as pp

CONTINUOUS_COLUMNS = pp.NUMERIC_COLUMNS + pp.HIGH_CARDINALITY_COLUMNS
TABLE_NAME = "patients"


# =========================================================================
# 1. Technique 1 — SMOTE (imbalanced-learn)
# =========================================================================
def generate_smote_datasets(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_tstr_per_class: int = 9000,
    random_state: int = config.RANDOM_STATE,
) -> dict:
    """Generate both 1:1 class-balanced training data and 100% synthetic TSTR
    datasets using SMOTE.

    The TSTR dataset contains zero real patient rows: both Class 0 and
    Class 1 samples consist exclusively of synthetic SMOTE interpolations.
    """
    # A) 1:1 balanced training set (oversample Class 1 to match Class 0 count)
    smote_bal = SMOTE(random_state=random_state)
    X_bal, y_bal = smote_bal.fit_resample(X_train, y_train)
    X_syn_pos = X_bal.iloc[len(X_train):].reset_index(drop=True)

    # B) Pure synthetic Class 0 samples for TSTR without copying real rows
    X_neg_real = X_train[y_train == 0]
    X_pos_real = X_train[y_train == 1]
    n_seed_neg = min(len(X_pos_real) // 2, len(X_neg_real))
    X_neg_seed = X_neg_real.sample(n=n_seed_neg, random_state=random_state)

    X_temp = pd.concat([X_neg_seed, X_pos_real], ignore_index=True)
    y_temp = pd.Series(
        [0] * len(X_neg_seed) + [1] * len(X_pos_real),
        name=config.TARGET,
    )
    smote_neg = SMOTE(
        sampling_strategy={0: len(X_neg_seed) + n_tstr_per_class},
        random_state=random_state,
    )
    X_temp_res, _ = smote_neg.fit_resample(X_temp, y_temp)
    X_syn_neg_tstr = X_temp_res.iloc[len(X_temp):].reset_index(drop=True)

    rng = np.random.default_rng(random_state)
    pos_idx = rng.choice(len(X_syn_pos), size=n_tstr_per_class, replace=False)
    X_syn_pos_tstr = X_syn_pos.iloc[pos_idx].reset_index(drop=True)

    X_tstr = pd.concat([X_syn_neg_tstr, X_syn_pos_tstr], ignore_index=True)
    y_tstr = pd.Series(
        [0] * len(X_syn_neg_tstr) + [1] * len(X_syn_pos_tstr),
        name=config.TARGET,
    )
    return {
        "X_balanced": X_bal,
        "y_balanced": y_bal,
        "X_syn_pos": X_syn_pos,
        "X_tstr": X_tstr,
        "y_tstr": y_tstr,
    }


# =========================================================================
# 2. Technique 2 — CTGAN (SDV: Synthetic Data Vault)
# =========================================================================
def _build_compact_train(
    X_train: pd.DataFrame,
    df_missing: pd.DataFrame,
) -> tuple:
    """Convert the 154-column matrix back into a structurally valid 42-column
    table (13 continuous + 29 categorical) for CTGAN training.

    This guarantees CTGAN samples exactly one mutually exclusive category
    per attribute before expanding back into the 154-column feature space.
    """
    low_card = [
        c for c in df_missing.columns
        if c != config.TARGET and c not in CONTINUOUS_COLUMNS
    ]
    cat_train = (
        df_missing.loc[X_train.index, low_card]
        .fillna("Missing")
        .astype(str)
    )
    compact = pd.concat([X_train[CONTINUOUS_COLUMNS], cat_train], axis=1)
    return compact, low_card


def _expand_to_encoded_space(
    df_compact: pd.DataFrame,
    low_card: list,
    target_columns: pd.Index,
) -> pd.DataFrame:
    """Expand 42-column CTGAN samples into the 154-column model matrix."""
    ohe_cols = [c for c in target_columns if c not in CONTINUOUS_COLUMNS]
    dummies = pd.get_dummies(df_compact[low_card], dtype=float)
    dummies = dummies.reindex(columns=ohe_cols, fill_value=0.0)
    combined = pd.concat(
        [df_compact[CONTINUOUS_COLUMNS].astype(float), dummies], axis=1
    )
    return combined[target_columns]


def _build_sdv_metadata(low_card: list) -> Metadata:
    """Construct an SDV 2.x single-table Metadata schema."""
    cols = {c: {"sdtype": "numerical"} for c in CONTINUOUS_COLUMNS}
    for c in low_card:
        cols[c] = {"sdtype": "categorical"}
    return Metadata.load_from_dict({
        "tables": {TABLE_NAME: {"columns": cols}}
    })


def generate_ctgan_datasets(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    df_missing: pd.DataFrame,
    fit_rows_per_class: int = 6000,
    epochs: int = 50,
    n_tstr_per_class: int = 9000,
    random_state: int = config.RANDOM_STATE,
) -> dict:
    """Generate 1:1 class-balanced and 100% synthetic TSTR datasets using
    SDV CTGANSynthesizer fitted strictly on X_train.
    """
    compact_train, low_card = _build_compact_train(X_train, df_missing)
    metadata = _build_sdv_metadata(low_card)

    pos_real = compact_train[y_train == 1]
    neg_real = compact_train[y_train == 0]
    pos_fit = pos_real.sample(
        n=min(fit_rows_per_class, len(pos_real)), random_state=random_state
    )
    neg_fit = neg_real.sample(
        n=min(fit_rows_per_class, len(neg_real)), random_state=random_state
    )

    ctgan_kwargs = {
        "epochs": epochs,
        "batch_size": 500,
        "generator_dim": (128, 128),
        "discriminator_dim": (128, 128),
        "enable_gpu": False,
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gen_pos = CTGANSynthesizer(metadata, **ctgan_kwargs)
        gen_pos.fit({TABLE_NAME: pos_fit})

        gen_neg = CTGANSynthesizer(metadata, **ctgan_kwargs)
        gen_neg.fit({TABLE_NAME: neg_fit})

        n_need_pos = int((y_train == 0).sum() - (y_train == 1).sum())
        raw_pos_bal = gen_pos.sample(num_rows=n_need_pos)[TABLE_NAME]
        raw_pos_tstr = gen_pos.sample(num_rows=n_tstr_per_class)[TABLE_NAME]
        raw_neg_tstr = gen_neg.sample(num_rows=n_tstr_per_class)[TABLE_NAME]

    X_syn_pos = _expand_to_encoded_space(
        raw_pos_bal, low_card, X_train.columns
    ).reset_index(drop=True)
    X_pos_tstr = _expand_to_encoded_space(
        raw_pos_tstr, low_card, X_train.columns
    ).reset_index(drop=True)
    X_neg_tstr = _expand_to_encoded_space(
        raw_neg_tstr, low_card, X_train.columns
    ).reset_index(drop=True)

    X_bal = pd.concat([X_train.reset_index(drop=True), X_syn_pos],
                      ignore_index=True)
    y_bal = pd.Series(
        np.concatenate([
            y_train.to_numpy(),
            np.ones(len(X_syn_pos), dtype=int),
        ]),
        name=config.TARGET,
    )

    X_tstr = pd.concat([X_neg_tstr, X_pos_tstr], ignore_index=True)
    y_tstr = pd.Series(
        [0] * len(X_neg_tstr) + [1] * len(X_pos_tstr),
        name=config.TARGET,
    )
    return {
        "X_balanced": X_bal,
        "y_balanced": y_bal,
        "X_syn_pos": X_syn_pos,
        "X_tstr": X_tstr,
        "y_tstr": y_tstr,
    }


# =========================================================================
# 3. Statistical Fidelity Tests (KS Test, Wasserstein, Correlation Delta)
# =========================================================================
def evaluate_statistical_fidelity(
    X_real: pd.DataFrame,
    X_synthetic: pd.DataFrame,
    columns: list = None,
) -> pd.DataFrame:
    """Compute column-wise Kolmogorov-Smirnov (KS) statistic, complementary
    KS similarity score (1 - KS), and Wasserstein-1 distance.
    """
    columns = columns or CONTINUOUS_COLUMNS
    rows = []
    for col in columns:
        r_vals = X_real[col].to_numpy()
        s_vals = X_synthetic[col].to_numpy()
        ks_res = ks_2samp(r_vals, s_vals)
        w_dist = wasserstein_distance(r_vals, s_vals)
        rows.append((
            col,
            float(ks_res.statistic),
            float(1.0 - ks_res.statistic),
            float(ks_res.pvalue),
            float(w_dist),
        ))

    df_res = pd.DataFrame(
        rows,
        columns=[
            "Feature",
            "KS_Statistic",
            "KS_Similarity_(1-KS)",
            "KS_p_value",
            "Wasserstein_Distance",
        ],
    )
    mean_row = pd.DataFrame([(
        "MEAN",
        df_res["KS_Statistic"].mean(),
        df_res["KS_Similarity_(1-KS)"].mean(),
        np.nan,
        df_res["Wasserstein_Distance"].mean(),
    )], columns=df_res.columns)
    return pd.concat([df_res, mean_row], ignore_index=True)


def correlation_difference_summary(
    X_real: pd.DataFrame,
    X_synthetic: pd.DataFrame,
    columns: list = None,
) -> dict:
    """Return mean, median, and max of |Corr_Real - Corr_Synthetic|."""
    columns = columns or CONTINUOUS_COLUMNS
    corr_real = X_real[columns].corr()
    corr_syn = X_synthetic[columns].corr()
    delta = (corr_real - corr_syn).abs()
    mask = ~np.eye(len(columns), dtype=bool)
    off_diag = delta.to_numpy()[mask]
    return {
        "Mean_|ΔCorr|": float(np.mean(off_diag)),
        "Median_|ΔCorr|": float(np.median(off_diag)),
        "Max_|ΔCorr|": float(np.max(off_diag)),
    }


# =========================================================================
# 4. ML Utility Benchmark (TSTR vs. TRTR — Accuracy Excluded!)
# =========================================================================
def evaluate_ml_utility(
    datasets: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Compare TRTR, TSTR (SMOTE / CTGAN), and 1:1 balanced (Real + Synthetic)
    training scenarios on the untouched real test split (X_test).

    Per project rules, Accuracy is omitted; only Macro F1, Weighted F1,
    ROC-AUC, and PR-AUC are reported.
    """
    learners = {
        "LogisticRegression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
    }

    rows = []
    for scenario_name, (X_tr, y_tr) in datasets.items():
        for model_name, base_clf in learners.items():
            clf = base_clf.__class__(**base_clf.get_params())
            clf.fit(X_tr, y_tr)
            prob = clf.predict_proba(X_test)[:, 1]
            pred = clf.predict(X_test)
            rows.append((
                scenario_name,
                model_name,
                len(X_tr),
                float(np.mean(y_tr)),
                float(f1_score(y_test, pred, average="macro")),
                float(f1_score(y_test, pred, average="weighted")),
                float(roc_auc_score(y_test, prob)),
                float(average_precision_score(y_test, prob)),
            ))

    return pd.DataFrame(
        rows,
        columns=[
            "Scenario",
            "Model",
            "Train_Rows",
            "Positive_Rate",
            "Macro_F1",
            "Weighted_F1",
            "ROC_AUC",
            "PR_AUC",
        ],
    )
