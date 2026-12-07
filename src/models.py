"""Phase 4: Baseline Perceptron, Tree-Based GBDT (LightGBM / XGBoost), and
Leakage-Free Hyperparameter Optimization with Optuna.

Specification mapping (Section 2.5, Section 3 - Student 2, Rubrics 3 & 4):
- Rule 1 (Accuracy Ban): Accuracy is NEVER computed or reported; only
  Macro F1-Score, Weighted F1-Score, ROC-AUC, and PR-AUC are used.
- Rule 2 (Model 1 — Baseline Perceptron): Scans learning rates (eta0) and
  class weights strictly on X_train via Stratified K-Fold CV; maps
  decision_function outputs through logistic sigmoid (expit) into (0, 1).
- Rule 3 (Model 2 — Tree-Based GBDT & Optuna): Compares LightGBM and XGBoost,
  optimizes hyperparameters via Optuna + StratifiedKFold strictly on X_train,
  and extracts feature importances.
- Rule 4 (Phase 5 Integration): Saves predictions, probabilities, and feature
  importances to data/processed/phase4_outputs.pkl for mandatory Plots 4, 5, 6.
"""

from pathlib import Path
import warnings

from lightgbm import LGBMClassifier
import numpy as np
import optuna
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Perceptron
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src import config
from src import preprocessing as pp

optuna.logging.set_verbosity(optuna.logging.WARNING)

PHASE4_OUTPUTS_PATH = config.PROCESSED_DATA_DIR / "phase4_outputs.pkl"
METRIC_COLUMNS = ["Macro_F1", "Weighted_F1", "ROC_AUC", "PR_AUC"]

DEFAULT_ETA0_GRID = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
DEFAULT_CLASS_WEIGHTS = ["balanced", None]


# =========================================================================
# 1. Shared Evaluation Helpers (Accuracy Strictly Excluded!)
# =========================================================================
def evaluate_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict:
    """Compute the four mandatory imbalanced classification metrics.

    Accuracy is omitted per project rules because majority-class predictions
    produce misleadingly high scores on imbalanced medical datasets.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    return {
        "Macro_F1": float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "Weighted_F1": float(
            f1_score(
                y_true_arr, y_pred_arr, average="weighted", zero_division=0
            )
        ),
        "ROC_AUC": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "PR_AUC": float(average_precision_score(y_true_arr, y_prob_arr)),
    }


def normalized_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Compute row-normalized confusion matrix for Mandatory Plot 6."""
    return confusion_matrix(y_true, y_pred, normalize="true")


# =========================================================================
# 2. Model 1 — Baseline Perceptron & Learning Rate Grid Search
# =========================================================================
def perceptron_probabilities(
    model: Perceptron,
    X: pd.DataFrame,
) -> np.ndarray:
    """Convert Perceptron decision_function margins via logistic sigmoid
    (expit) monotonically into (0, 1) pseudo-probabilities.

    Because expit is strictly monotonic, ROC-AUC and PR-AUC rankings remain
    exact while preserving the z=0 <-> p=0.5 decision boundary.
    """
    raw_scores = model.decision_function(np.asarray(X, dtype=float))
    return np.asarray(expit(raw_scores), dtype=float)


def build_perceptron(
    eta0: float = 0.01,
    class_weight: str = "balanced",
    max_iter: int = 1000,
    tol: float = 1e-3,
    random_state: int = config.RANDOM_STATE,
) -> Perceptron:
    """Instantiate a Perceptron with specified eta0 and class_weight."""
    return Perceptron(
        eta0=eta0,
        class_weight=class_weight,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )


def tune_perceptron(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    eta0_grid: list = None,
    class_weights: list = None,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> tuple:
    """Search learning rates (eta0) and class weights strictly on X_train
    using Stratified K-Fold cross-validation.

    To guarantee zero data leakage, X_test is never accessed here. The top
    configuration balancing CV Macro_F1, ROC_AUC, and PR_AUC is refitted on
    all of X_train and returned.
    """
    eta0_grid = eta0_grid or DEFAULT_ETA0_GRID
    class_weights = class_weights or DEFAULT_CLASS_WEIGHTS

    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train, dtype=int)
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    rows = []
    for cw in class_weights:
        cw_label = "balanced" if cw == "balanced" else "None (Unweighted)"
        for eta0 in eta0_grid:
            fold_metrics = []
            for tr_idx, val_idx in skf.split(X_arr, y_arr):
                clf = build_perceptron(
                    eta0=eta0,
                    class_weight=cw,
                    random_state=random_state,
                )
                clf.fit(X_arr[tr_idx], y_arr[tr_idx])
                y_val_pred = clf.predict(X_arr[val_idx])
                y_val_prob = perceptron_probabilities(clf, X_arr[val_idx])
                fold_metrics.append(
                    evaluate_predictions(
                        y_arr[val_idx], y_val_pred, y_val_prob
                    )
                )

            fold_df = pd.DataFrame(fold_metrics)
            rows.append({
                "eta0": float(eta0),
                "class_weight": cw_label,
                "raw_class_weight": cw,
                "CV_Macro_F1": float(fold_df["Macro_F1"].mean()),
                "CV_Macro_F1_Std": float(fold_df["Macro_F1"].std()),
                "CV_Weighted_F1": float(fold_df["Weighted_F1"].mean()),
                "CV_ROC_AUC": float(fold_df["ROC_AUC"].mean()),
                "CV_PR_AUC": float(fold_df["PR_AUC"].mean()),
            })

    tuning_df = pd.DataFrame(rows)
    tuning_df["Selection_Score"] = (
        tuning_df["CV_Macro_F1"]
        + tuning_df["CV_ROC_AUC"]
        + tuning_df["CV_PR_AUC"]
    ) / 3.0
    tuning_df = tuning_df.sort_values(
        by=["Selection_Score", "CV_PR_AUC", "CV_Macro_F1"],
        ascending=False,
    ).reset_index(drop=True)

    best_row = tuning_df.iloc[0]
    best_params = {
        "eta0": float(best_row["eta0"]),
        "class_weight": best_row["raw_class_weight"],
    }

    best_model = build_perceptron(
        eta0=best_params["eta0"],
        class_weight=best_params["class_weight"],
        random_state=random_state,
    )
    best_model.fit(X_arr, y_arr)

    display_df = tuning_df.drop(columns=["raw_class_weight"])
    return best_model, display_df, best_params


# =========================================================================
# 3. Model 2 — Tree-Based GBDT (LightGBM / XGBoost) & Optuna Optimization
# =========================================================================
def build_baseline_lightgbm(
    scale_pos_weight: float = 1.0,
    random_state: int = config.RANDOM_STATE,
) -> LGBMClassifier:
    """Create a default baseline LightGBM classifier."""
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def build_baseline_xgboost(
    scale_pos_weight: float = 1.0,
    random_state: int = config.RANDOM_STATE,
) -> XGBClassifier:
    """Create a default baseline XGBoost classifier."""
    return XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def compare_gbdt_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Compare LightGBM vs. XGBoost strictly on X_train with Stratified
    K-Fold CV before running Optuna tuning.
    """
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train, dtype=int)
    pos_ratio = float((y_arr == 0).sum() / max((y_arr == 1).sum(), 1))

    candidates = {
        "LightGBM (Default - Balanced)": lambda: build_baseline_lightgbm(
            scale_pos_weight=pos_ratio, random_state=random_state
        ),
        "XGBoost (Default - Balanced)": lambda: build_baseline_xgboost(
            scale_pos_weight=pos_ratio, random_state=random_state
        ),
    }

    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    rows = []
    for name, builder in candidates.items():
        fold_metrics = []
        for tr_idx, val_idx in skf.split(X_arr, y_arr):
            clf = builder()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_arr[tr_idx], y_arr[tr_idx])
                y_val_pred = clf.predict(X_arr[val_idx])
                y_val_prob = clf.predict_proba(X_arr[val_idx])[:, 1]
            fold_metrics.append(
                evaluate_predictions(y_arr[val_idx], y_val_pred, y_val_prob)
            )

        fold_df = pd.DataFrame(fold_metrics)
        rows.append({
            "Model_Candidate": name,
            "CV_Macro_F1": float(fold_df["Macro_F1"].mean()),
            "CV_Weighted_F1": float(fold_df["Weighted_F1"].mean()),
            "CV_ROC_AUC": float(fold_df["ROC_AUC"].mean()),
            "CV_PR_AUC": float(fold_df["PR_AUC"].mean()),
        })
    return pd.DataFrame(rows)


def optimize_gbdt_with_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 20,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
) -> tuple:
    """Tune LightGBM hyperparameters using Optuna (TPE Sampler) and
    StratifiedKFold strictly on X_train (zero data leakage).

    Parameters
    ----------
    X_train : pd.DataFrame
        Processed training features (81,412 x 154).
    y_train : pd.Series
        Binary training target (readmitted_30d).
    n_trials : int
        Number of Optuna optimization trials.
    n_splits : int
        Number of Stratified K-Fold splits.

    Returns
    -------
    best_model : LGBMClassifier
        Best model refitted on all of X_train.
    best_params : dict
        Best hyperparameter dictionary discovered by Optuna.
    trials_df : pd.DataFrame
        Trial history containing parameters and CV metrics.
    study : optuna.Study
        Completed Optuna study object.
    """
    X_arr = np.asarray(X_train, dtype=float)
    y_arr = np.asarray(y_train, dtype=int)
    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 150, 400, step=50
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.02, 0.12, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 30, 200
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.5, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-3, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 10.0, log=True
            ),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 4.5, 7.5
            ),
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }

        fold_metrics = []
        for tr_idx, val_idx in skf.split(X_arr, y_arr):
            model = LGBMClassifier(**params)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_arr[tr_idx], y_arr[tr_idx])
                y_val_pred = model.predict(X_arr[val_idx])
                y_val_prob = model.predict_proba(X_arr[val_idx])[:, 1]
            fold_metrics.append(
                evaluate_predictions(y_arr[val_idx], y_val_pred, y_val_prob)
            )

        fold_df = pd.DataFrame(fold_metrics)
        mean_macro_f1 = float(fold_df["Macro_F1"].mean())
        mean_weighted_f1 = float(fold_df["Weighted_F1"].mean())
        mean_roc_auc = float(fold_df["ROC_AUC"].mean())
        mean_pr_auc = float(fold_df["PR_AUC"].mean())

        trial.set_user_attr("CV_Macro_F1", mean_macro_f1)
        trial.set_user_attr("CV_Weighted_F1", mean_weighted_f1)
        trial.set_user_attr("CV_ROC_AUC", mean_roc_auc)
        trial.set_user_attr("CV_PR_AUC", mean_pr_auc)

        # Composite objective maximizing minority-class F1 alongside PR/ROC
        return 0.50 * mean_macro_f1 + 0.25 * mean_pr_auc + 0.25 * mean_roc_auc

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {
        **study.best_params,
        "subsample_freq": 1,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    best_model = LGBMClassifier(**best_params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best_model.fit(X_arr, y_arr)

    trial_rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        trial_rows.append({
            "Trial": int(t.number),
            "Objective_Score": float(t.value),
            "CV_Macro_F1": float(t.user_attrs["CV_Macro_F1"]),
            "CV_Weighted_F1": float(t.user_attrs["CV_Weighted_F1"]),
            "CV_ROC_AUC": float(t.user_attrs["CV_ROC_AUC"]),
            "CV_PR_AUC": float(t.user_attrs["CV_PR_AUC"]),
            **t.params,
        })
    trials_df = pd.DataFrame(trial_rows).sort_values(
        by="Objective_Score", ascending=False
    ).reset_index(drop=True)

    return best_model, best_params, trials_df, study


def predict_gbdt(
    model,
    X: pd.DataFrame,
) -> tuple:
    """Return predicted labels (y_pred) and positive probabilities (y_prob)."""
    X_arr = np.asarray(X, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y_pred = np.asarray(model.predict(X_arr), dtype=int)
        y_prob = np.asarray(model.predict_proba(X_arr)[:, 1], dtype=float)
    return y_pred, y_prob


# =========================================================================
# 4. GBDT Feature Importances (For Mandatory Plot 4: TabNet vs. GBDT)
# =========================================================================
def extract_feature_importances(
    model,
    feature_names: list,
) -> pd.DataFrame:
    """Extract raw, normalized (sum=1), and percentage (%) feature
    importances into a descending-sorted DataFrame.
    """
    raw_imp = np.asarray(model.feature_importances_, dtype=float)
    total = float(raw_imp.sum()) or 1.0
    norm_imp = raw_imp / total

    df_imp = pd.DataFrame({
        "Feature": list(feature_names),
        "Importance_Score": raw_imp,
        "Importance_Ratio": norm_imp,
        "Importance_%": norm_imp * 100.0,
    })
    return df_imp.sort_values(
        by="Importance_Score", ascending=False
    ).reset_index(drop=True)


def aggregate_feature_importances(
    encoded_imp_df: pd.DataFrame,
    raw_columns: list = None,
) -> pd.DataFrame:
    """Aggregate 154 encoded (one-hot + continuous) feature importances back
    into their 42 parent clinical attributes for Phase 5 alignment.
    """
    if raw_columns is None:
        raw_columns = list(pp.NUMERIC_COLUMNS) + list(
            pp.HIGH_CARDINALITY_COLUMNS
        )

    known_continuous = set(pp.NUMERIC_COLUMNS) | set(
        pp.HIGH_CARDINALITY_COLUMNS
    )
    sorted_raw = sorted(raw_columns, key=len, reverse=True)

    def map_to_parent(col_name: str) -> str:
        if col_name in known_continuous:
            return col_name
        for parent in sorted_raw:
            if col_name == parent or col_name.startswith(f"{parent}_"):
                return parent
        return col_name.rsplit("_", 1)[0]

    grouped = encoded_imp_df.copy()
    grouped["Parent_Feature"] = grouped["Feature"].map(map_to_parent)
    agg_df = (
        grouped.groupby("Parent_Feature", as_index=False)["Importance_Score"]
        .sum()
        .rename(columns={"Parent_Feature": "Feature"})
    )
    total = float(agg_df["Importance_Score"].sum()) or 1.0
    agg_df["Importance_Ratio"] = agg_df["Importance_Score"] / total
    agg_df["Importance_%"] = agg_df["Importance_Ratio"] * 100.0
    return agg_df.sort_values(
        by="Importance_Score", ascending=False
    ).reset_index(drop=True)


# =========================================================================
# 5. Phase 4 Summary Table & Phase 5 Serialization Helpers
# =========================================================================
def evaluate_models_on_test(
    models_dict: dict,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Aggregate test-set metrics for multiple models into one table."""
    rows = []
    for model_name, payload in models_dict.items():
        metrics = evaluate_predictions(
            y_test, payload["y_pred"], payload["y_prob"]
        )
        rows.append({"Model": model_name, **metrics})
    return pd.DataFrame(rows)


def save_phase4_outputs(
    outputs: dict,
    path: Path = None,
) -> Path:
    """Persist Perceptron and tuned GBDT predictions and importances to disk
    for Phase 5 mandatory plots 4, 5, and 6.
    """
    target_path = Path(path) if path is not None else PHASE4_OUTPUTS_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(outputs, target_path)
    return target_path


def load_phase4_outputs(path: Path = None) -> dict:
    """Load persisted Phase 4 predictions, probabilities, and importances."""
    target_path = Path(path) if path is not None else PHASE4_OUTPUTS_PATH
    return pd.read_pickle(target_path)


def get_phase5_plot_payload(path: Path = None) -> dict:
    """Return formatted dictionary ready for Phase 5 plotting functions."""
    data = load_phase4_outputs(path=path)
    return {
        "y_test": data["y_test"],
        "models": {
            "Perceptron (Baseline)": {
                "y_pred": data["perceptron"]["y_pred"],
                "y_prob": data["perceptron"]["y_prob"],
                "metrics": data["perceptron"]["metrics"],
                "confusion_matrix_norm": data["perceptron"][
                    "confusion_matrix_norm"
                ],
            },
            "LightGBM (Optuna GBDT)": {
                "y_pred": data["gbdt"]["y_pred"],
                "y_prob": data["gbdt"]["y_prob"],
                "metrics": data["gbdt"]["metrics"],
                "confusion_matrix_norm": data["gbdt"][
                    "confusion_matrix_norm"
                ],
            },
        },
        "gbdt_feature_importances_154": data["gbdt"]["feature_importances"],
        "gbdt_feature_importances_42": data["gbdt"][
            "feature_importances_grouped"
        ],
    }
