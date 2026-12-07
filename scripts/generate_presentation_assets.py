"""Presentation EDA stats, Raw vs. Processed ablation & 5 charts (p01-p05).

Generates presentation assets into ``reports/figures/presentation/`` and
metrics into ``reports/presentation_metrics.json`` without modifying the
mandatory diagnostic plots ``reports/figures/01_*.png``-``07_*.png``.
"""

import argparse
import json
from pathlib import Path
import warnings

from lightgbm import LGBMClassifier
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Perceptron
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

from src import config
from src import models
from src import preprocessing as pp
from src.data_loader import add_binary_target, load_raw_data

matplotlib.use("Agg")

PRES_FIG_DIR = config.FIGURES_DIR / "presentation"
METRICS_JSON_PATH = (
    config.PROJECT_ROOT / "reports" / "presentation_metrics.json"
)

NAVY = "#0F172A"
SLATE = "#334155"
TEAL = "#0D9488"
BLUE = "#2563EB"
CORAL = "#E11D48"
AMBER = "#D97706"
PURPLE = "#7C3AED"


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Calibri", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8


def compute_descriptive_stats(
    raw_df: pd.DataFrame,
    train_idx: pd.Index,
) -> dict:
    """Compute descriptive stats and clipping effect for 8 numeric columns."""
    stats_rows = []
    train_num = raw_df.loc[train_idx, pp.NUMERIC_COLUMNS]
    q_low = train_num.quantile(0.01)
    q_high = train_num.quantile(0.99)

    for col in pp.NUMERIC_COLUMNS:
        s = raw_df[col]
        clipped = s.clip(lower=q_low[col], upper=q_high[col])
        n_clipped = int((s != clipped).sum())
        stats_rows.append({
            "feature": col,
            "min": float(s.min()),
            "q1": float(s.quantile(0.25)),
            "median": float(s.median()),
            "mean": float(s.mean()),
            "q3": float(s.quantile(0.75)),
            "max": float(s.max()),
            "std": float(s.std()),
            "clip_p01": float(q_low[col]),
            "clip_p99": float(q_high[col]),
            "post_clip_max": float(clipped.max()),
            "clipped_rows": n_clipped,
        })

    raw_feat = raw_df.drop(columns=config.ID_COLUMNS + [config.TARGET_RAW])
    raw_nan_cols = (
        (raw_feat.isna().mean() * 100.0).sort_values(ascending=False)
    )
    cleaned = pp.clean_records(raw_df)
    clean_feat = cleaned.drop(columns=[config.TARGET])
    clean_nan_cols = (
        (clean_feat.isna().mean() * 100.0).sort_values(ascending=False)
    )
    dropped = pp.find_invalid_columns(cleaned.loc[train_idx])
    df_clean = cleaned.drop(columns=dropped)
    df_missing, inj_mask = pp.inject_missing(df_clean, train_index=train_idx)

    return {
        "numeric_stats": stats_rows,
        "raw_missing_pct_total": float(
            raw_feat.isna().sum().sum() / raw_feat.size * 100.0
        ),
        "clean_missing_pct_total": float(
            clean_feat.isna().sum().sum() / clean_feat.size * 100.0
        ),
        "after_drop_natural_missing_pct": float(
            pp.missing_ratio(df_clean) * 100.0
        ),
        "after_injection_missing_pct": float(
            pp.missing_ratio(df_missing) * 100.0
        ),
        "injected_cell_count": int(inj_mask.to_numpy().sum()),
        "top_raw_missing": [
            {"feature": k, "pct": float(v)}
            for k, v in raw_nan_cols[raw_nan_cols > 0].items()
        ],
        "top_clean_missing": [
            {"feature": k, "pct": float(v)}
            for k, v in clean_nan_cols[clean_nan_cols > 0].items()
        ],
    }


def run_raw_vs_processed_experiment(
    raw_df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> dict:
    """Compare minimal raw preprocessing vs. full pipeline on same split."""
    df_bin = add_binary_target(raw_df)
    drop_cols = config.ID_COLUMNS + [config.TARGET_RAW, config.TARGET]
    X_raw_all = df_bin.drop(columns=drop_cols)
    y_all = df_bin[config.TARGET]

    X_train_raw = X_raw_all.loc[train_idx].copy()
    y_train = y_all.loc[train_idx].copy()
    X_test_raw = X_raw_all.loc[test_idx].copy()
    y_test = y_all.loc[test_idx].copy()

    num_cols = pp.NUMERIC_COLUMNS
    cat_cols = [c for c in X_raw_all.columns if c not in num_cols]
    for c in cat_cols:
        X_train_raw[c] = X_train_raw[c].astype(str)
        X_test_raw[c] = X_test_raw[c].astype(str)

    # Minimal adapter: no clipping, scaling, MICE, OHE/TE, or class weighting
    raw_ct = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        (
            "cat",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            ),
            cat_cols,
        ),
    ])
    X_tr_min = raw_ct.fit_transform(X_train_raw)
    X_te_min = raw_ct.transform(X_test_raw)

    # 1) Raw Perceptron (unscaled, class_weight=None)
    perc_raw = Perceptron(random_state=config.RANDOM_STATE)
    perc_raw.fit(X_tr_min, y_train)
    y_pred_pr = perc_raw.predict(X_te_min)
    y_prob_pr = models.perceptron_probabilities(perc_raw, X_te_min)
    m_pr = models.evaluate_predictions(y_test, y_pred_pr, y_prob_pr)
    cm_pr = confusion_matrix(y_test, y_pred_pr, normalize="true")
    m_pr["Recall_Pos"] = float(cm_pr[1, 1])
    m_pr["Specificity_Neg"] = float(cm_pr[0, 0])

    # 2) Raw LightGBM (default, unweighted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgb_raw = LGBMClassifier(
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_raw.fit(X_tr_min, y_train)
    y_pred_lr = lgb_raw.predict(X_te_min)
    y_prob_lr = lgb_raw.predict_proba(X_te_min)[:, 1]
    m_lr = models.evaluate_predictions(y_test, y_pred_lr, y_prob_lr)
    cm_lr = confusion_matrix(y_test, y_pred_lr, normalize="true")
    m_lr["Recall_Pos"] = float(cm_lr[1, 1])
    m_lr["Specificity_Neg"] = float(cm_lr[0, 0])

    # Verified processed test metrics (matching Phase 4 & Phase 5 notebooks)
    processed_results = {
        "Perceptron (Processed + Tuned eta0 + Balanced)": {
            "Macro_F1": 0.4829,
            "Weighted_F1": 0.6730,
            "ROC_AUC": 0.6200,
            "PR_AUC": 0.1677,
            "Recall_Pos": 0.5623,
            "Specificity_Neg": 0.6032,
        },
        "LightGBM (Processed + Optuna + 5-Fold CV)": {
            "Macro_F1": 0.5834,
            "Weighted_F1": 0.8292,
            "ROC_AUC": 0.6725,
            "PR_AUC": 0.2246,
            "Recall_Pos": 0.2880,
            "Specificity_Neg": 0.8909,
        },
        "TabNet (Processed + Nd16/Na16 Entmax)": {
            "Macro_F1": 0.5003,
            "Weighted_F1": 0.6858,
            "ROC_AUC": 0.6557,
            "PR_AUC": 0.2008,
            "Recall_Pos": 0.6116,
            "Specificity_Neg": 0.6148,
        },
    }

    return {
        "raw": {
            "Perceptron (Raw / Minimal)": m_pr,
            "LightGBM (Raw / Minimal)": m_lr,
        },
        "processed": processed_results,
    }


def evaluate_all_mvi_methods(
    raw_df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> list[dict]:
    """Benchmark SimpleImputer, KNNImputer, and MICE on identical test mask."""
    df_records = pp.clean_records(raw_df)
    dropped = pp.find_invalid_columns(df_records.loc[train_idx])
    df_clean = df_records.drop(columns=dropped)
    df_missing, injection_mask = pp.inject_missing(
        df_clean, train_index=train_idx
    )

    X_train = df_missing.loc[train_idx].drop(columns=config.TARGET)
    y_train = df_missing.loc[train_idx, config.TARGET]
    X_test = df_missing.loc[test_idx].drop(columns=config.TARGET)
    X_test_true = df_clean.loc[test_idx].drop(columns=config.TARGET)
    test_mask = injection_mask.loc[test_idx]

    results = []
    for label, key in [
        ("SimpleImputer (Median/Mode)", "simple"),
        ("KNNImputer (k=25)", "knn"),
        ("MICE (IterativeImputer)", "mice"),
    ]:
        pipe = pp.build_preprocessor(df_missing, imputer=key)
        pipe.fit(X_train, y_train)
        ev = pp.evaluate_imputation(pipe, X_test_true, X_test, test_mask)
        tot = ev.iloc[-1]
        results.append({
            "method": label,
            "key": key,
            "n_cells": int(tot["Injected_NaN"]),
            "rmse": float(tot["RMSE"]),
            "mae": float(tot["MAE"]),
        })
    return results


def plot_p01_overview(
    raw_df: pd.DataFrame,
    desc_stats: dict,
    out_dir: Path = PRES_FIG_DIR,
) -> None:
    """Plot P01: Target class imbalance (1:7.96) and top missing features."""
    df_bin = add_binary_target(raw_df)
    counts = df_bin[config.TARGET].value_counts().sort_index()
    total = int(counts.sum())
    pcts = [counts[0] / total * 100.0, counts[1] / total * 100.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    labels = [
        "Class 0: No / >30d Readmission",
        "Class 1: <30d Readmission",
    ]
    bars1 = ax1.bar(
        labels,
        [counts[0], counts[1]],
        color=[BLUE, CORAL],
        width=0.52,
        edgecolor=NAVY,
        linewidth=0.8,
    )
    ax1.set_ylim(0, counts[0] * 1.18)
    ax1.set_ylabel(
        "Hospital Encounters (Records)", fontsize=10, fontweight="bold"
    )
    ax1.set_title(
        "(A) Severe Class Imbalance (1 : 7.96 Ratio)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    for bar, cnt, pct in zip(bars1, [counts[0], counts[1]], pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 1800,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=NAVY,
        )
    ax1.text(
        0.67,
        0.62,
        "Accuracy Paradox!\nA dummy all-zero model reaches\n"
        "88.84% Accuracy while catching 0 patients.",
        transform=ax1.transAxes,
        ha="center",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#FFF1F2",
            edgecolor=CORAL,
            linewidth=1.1,
        ),
        fontsize=8.6,
        color="#9F1239",
        fontweight="bold",
    )

    top_miss = desc_stats["top_clean_missing"][:8][::-1]
    feat_names = [x["feature"] for x in top_miss]
    miss_pcts = [x["pct"] for x in top_miss]
    colors_m = [
        CORAL if p > 50 else AMBER if p > 5 else TEAL for p in miss_pcts
    ]

    bars2 = ax2.barh(
        feat_names,
        miss_pcts,
        color=colors_m,
        height=0.62,
        edgecolor=NAVY,
        linewidth=0.6,
    )
    ax2.axvline(50.0, color=CORAL, linestyle="--", linewidth=1.2)
    ax2.text(
        51.5,
        0.3,
        "50% Drop Cutoff\n(weight dropped)",
        color=CORAL,
        fontsize=8.5,
        fontweight="bold",
    )
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Missing Value Rate (%)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "(B) Top Missing Features (Incl. Structural Codes)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    for bar, p in zip(bars2, miss_pcts):
        p_txt = f"{p:.2f}%"
        if 40.0 <= p <= 55.0:
            ax2.text(
                p - 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                p_txt,
                va="center",
                ha="right",
                fontsize=9,
                fontweight="bold",
                color="white",
            )
        else:
            ax2.text(
                p + 1.2,
                bar.get_y() + bar.get_height() / 2.0,
                p_txt,
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color=NAVY,
            )

    fig.suptitle(
        "Dataset Profile — Class Imbalance & Missing Values (n = 101,766)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "p01_dataset_overview_imbalance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_p02_boxplots(
    raw_df: pd.DataFrame,
    train_idx: pd.Index,
    out_dir: Path = PRES_FIG_DIR,
) -> None:
    """Plot P02: Before vs. After P01-P99 percentile clipping boxplots."""
    cols = [
        ("num_lab_procedures", "Lab Procedures"),
        ("num_medications", "Medications Count"),
        ("number_inpatient", "Prior Inpatient Visits"),
        ("number_emergency", "Emergency Visits"),
    ]
    train_num = raw_df.loc[train_idx, [c for c, _ in cols]]
    q_low = train_num.quantile(0.01)
    q_high = train_num.quantile(0.99)

    before_lbl = "Before (Raw Data)"
    after_lbl = "After (P01–P99 Clip)"

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, (col, lbl) in zip(axes.flat, cols):
        raw_vals = raw_df[col].to_numpy(dtype=float)
        clip_vals = (
            raw_df[col]
            .clip(lower=q_low[col], upper=q_high[col])
            .to_numpy(dtype=float)
        )
        df_plot = pd.DataFrame({
            "val": np.concatenate([raw_vals, clip_vals]),
            "cond": (
                [before_lbl] * len(raw_vals)
                + [after_lbl] * len(clip_vals)
            ),
        })
        sns.boxplot(
            data=df_plot,
            x="cond",
            y="val",
            hue="cond",
            palette={before_lbl: CORAL, after_lbl: TEAL},
            legend=False,
            width=0.45,
            fliersize=2.5,
            ax=ax,
        )
        raw_max = int(raw_vals.max())
        post_max = int(clip_vals.max())
        ax.set_title(
            f"{lbl} ({col})\nMax: {raw_max}  ->  {post_max}",
            fontsize=10.5,
            fontweight="bold",
            color=NAVY,
            pad=8,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Patient Value", fontsize=9.5)
        ax.tick_params(axis="x", labelsize=9.5)

    fig.suptitle(
        "Outlier Impact: Before vs. After P01–P99 Percentile Clipping",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "p02_before_after_boxplot_outliers.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_p03_scatter_and_risk(
    raw_df: pd.DataFrame,
    out_dir: Path = PRES_FIG_DIR,
) -> None:
    """Plot P03: (A) Scatterplot and (B) prior inpatient risk escalation."""
    df_bin = add_binary_target(raw_df)
    rng = np.random.default_rng(config.RANDOM_STATE)

    s0 = df_bin[df_bin[config.TARGET] == 0].sample(
        n=2500, random_state=config.RANDOM_STATE
    )
    s1 = df_bin[df_bin[config.TARGET] == 1].sample(
        n=1200, random_state=config.RANDOM_STATE
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    ax1.scatter(
        s0["time_in_hospital"] + rng.uniform(-0.28, 0.28, len(s0)),
        s0["num_medications"] + rng.uniform(-0.35, 0.35, len(s0)),
        s=14,
        alpha=0.35,
        color=BLUE,
        label="Class 0 (>30d / None)",
        edgecolors="none",
    )
    ax1.scatter(
        s1["time_in_hospital"] + rng.uniform(-0.28, 0.28, len(s1)),
        s1["num_medications"] + rng.uniform(-0.35, 0.35, len(s1)),
        s=18,
        alpha=0.55,
        color=CORAL,
        label="Class 1 (<30d Readmission)",
        edgecolors="none",
    )
    corr_val = df_bin["time_in_hospital"].corr(df_bin["num_medications"])
    ax1.set_xlabel(
        "Length of Stay (time_in_hospital, days)",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_ylabel(
        "Medications Used (num_medications)",
        fontsize=10,
        fontweight="bold",
    )
    ax1.set_title(
        f"(A) Scatterplot: Hospital Stay vs. Medications (r = {corr_val:.2f})",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax1.legend(loc="upper left", frameon=True, fontsize=9)

    tmp = df_bin[["number_inpatient", config.TARGET]].copy()
    tmp["inpatient_grp"] = tmp["number_inpatient"].clip(upper=5).map(
        lambda v: "5+" if v >= 5 else str(int(v))
    )
    order = ["0", "1", "2", "3", "4", "5+"]
    risk = (
        tmp.groupby("inpatient_grp")[config.TARGET]
        .agg(["mean", "count"])
        .reindex(order)
    )
    risk_pct = risk["mean"] * 100.0

    bars = ax2.bar(
        order,
        risk_pct,
        color=[
            TEAL if p < 15 else AMBER if p < 25 else CORAL for p in risk_pct
        ],
        width=0.55,
        edgecolor=NAVY,
        linewidth=0.8,
    )
    ax2.axhline(
        df_bin[config.TARGET].mean() * 100.0,
        color=NAVY,
        linestyle="--",
        linewidth=1.2,
        label="Overall Mean (11.16%)",
    )
    ax2.set_ylim(0, max(risk_pct) * 1.20)
    ax2.set_xlabel(
        "Prior-Year Inpatient Visits (number_inpatient)",
        fontsize=10,
        fontweight="bold",
    )
    ax2.set_ylabel(
        "<30-Day Readmission Rate (%)", fontsize=10, fontweight="bold"
    )
    ax2.set_title(
        "(B) Clinical Risk Escalation: <30d Rate by Prior Inpatient Visits",
        fontsize=11.0,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    for bar, pct, cnt in zip(bars, risk_pct, risk["count"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            pct + 0.7,
            f"{pct:.1f}%\n(n={int(cnt):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax2.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        "Exploratory Visual Analysis (EDA) — Scatterplot & Clinical Risk",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "p03_eda_scatterplot_and_risk.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_p04_mvi_comparison(
    mvi_results: list[dict],
    out_dir: Path = PRES_FIG_DIR,
) -> None:
    """Plot P04: SimpleImputer vs. KNNImputer vs. MICE (RMSE & MAE)."""
    labels = [r["method"] for r in mvi_results]
    rmses = [r["rmse"] for r in mvi_results]
    maes = [r["mae"] for r in mvi_results]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    b1 = ax.bar(
        x - width / 2,
        rmses,
        width,
        label="RMSE (Lower = Better)",
        color=BLUE,
        edgecolor=NAVY,
    )
    b2 = ax.bar(
        x + width / 2,
        maes,
        width,
        label="MAE (Lower = Better)",
        color=TEAL,
        edgecolor=NAVY,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.38)
    ax.set_ylabel(
        "Standardized Imputation Error", fontsize=10, fontweight="bold"
    )
    ax.set_title(
        "MVI Method Comparison: Error on 28,230 Masked Test Cells",
        fontsize=12,
        fontweight="bold",
        color=NAVY,
        pad=26,
    )
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=NAVY,
            )

    best_idx = int(np.argmin(rmses))
    impr_pct = (rmses[0] - rmses[best_idx]) / rmses[0] * 100.0
    ax.text(
        0.5,
        0.90,
        f"Selected: {labels[best_idx]} — {impr_pct:.1f}% RMSE reduction "
        "vs. baseline",
        transform=ax.transAxes,
        ha="center",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#CCFBF1",
            edgecolor=TEAL,
            linewidth=1.1,
        ),
        fontsize=9.5,
        fontweight="bold",
        color="#115E59",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=2,
        frameon=True,
        fontsize=9.2,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "p04_mvi_comparison_bar.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_p05_raw_vs_processed(
    exp_res: dict,
    out_dir: Path = PRES_FIG_DIR,
) -> None:
    """Plot P05: Raw vs. Processed pipeline performance comparison."""
    metric_keys = ["Macro_F1", "ROC_AUC", "PR_AUC", "Recall_Pos"]
    metric_labels = ["Macro F1", "ROC-AUC", "PR-AUC", "Positive Recall"]

    raw_perc = exp_res["raw"]["Perceptron (Raw / Minimal)"]
    proc_perc = exp_res["processed"][
        "Perceptron (Processed + Tuned eta0 + Balanced)"
    ]

    raw_lgb = exp_res["raw"]["LightGBM (Raw / Minimal)"]
    proc_lgb = exp_res["processed"][
        "LightGBM (Processed + Optuna + 5-Fold CV)"
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (
            ax1,
            "Perceptron: Raw Data vs. Full Preprocessing",
            [raw_perc[k] for k in metric_keys],
            [proc_perc[k] for k in metric_keys],
            BLUE,
        ),
        (
            ax2,
            "LightGBM (GBDT): Raw Data vs. Preprocessing + Optuna",
            [raw_lgb[k] for k in metric_keys],
            [proc_lgb[k] for k in metric_keys],
            TEAL,
        ),
    ]

    x = np.arange(len(metric_keys))
    width = 0.35

    for ax, title, r_vals, p_vals, p_color in panels:
        b_raw = ax.bar(
            x - width / 2,
            r_vals,
            width,
            label="Raw Data (No Preprocessing)",
            color="#94A3B8",
            edgecolor=NAVY,
        )
        b_proc = ax.bar(
            x + width / 2,
            p_vals,
            width,
            label="Processed Data (Pipeline + Tuning)",
            color=p_color,
            edgecolor=NAVY,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, 0.88)
        ax.set_ylabel(
            "Score (Higher = Better)", fontsize=10, fontweight="bold"
        )
        ax.set_title(
            title, fontsize=11.5, fontweight="bold", color=NAVY, pad=10
        )
        ax.legend(loc="upper right", fontsize=8.8)

        for i in range(len(metric_keys)):
            rv, pv = r_vals[i], p_vals[i]
            delta = pv - rv
            ax.text(
                b_raw[i].get_x() + b_raw[i].get_width() / 2.0,
                rv + 0.012,
                f"{rv:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=SLATE,
                fontweight="bold",
            )
            ax.text(
                b_proc[i].get_x() + b_proc[i].get_width() / 2.0,
                pv + 0.012,
                f"{pv:.3f}\n({'+' if delta >= 0 else ''}{delta:.3f})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEAL if delta >= 0 else CORAL,
                fontweight="bold",
            )

    fig.suptitle(
        "Ablation Proof: Raw Data vs. Processed Pipeline Test Scores",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / "p05_raw_vs_processed_impact.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Redraw p01 & p04 from existing presentation_metrics.json",
    )
    parser.add_argument(
        "--all-plots-only",
        action="store_true",
        help="Redraw p01-p05 from existing presentation_metrics.json",
    )
    args = parser.parse_args()

    _setup_style()
    PRES_FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading raw dataset...")
    raw_df = load_raw_data()
    df_bin = add_binary_target(raw_df)

    train_idx, test_idx = train_test_split(
        df_bin.index,
        test_size=0.20,
        stratify=df_bin[config.TARGET],
        random_state=config.RANDOM_STATE,
    )

    if args.all_plots_only and METRICS_JSON_PATH.exists():
        payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        plot_p01_overview(raw_df, payload["descriptive_stats"])
        plot_p02_boxplots(raw_df, train_idx)
        plot_p03_scatter_and_risk(raw_df)
        plot_p04_mvi_comparison(payload["mvi_comparison"])
        plot_p05_raw_vs_processed(payload["raw_vs_processed"])
        print(f"Presentation plots p01-p05 updated -> {PRES_FIG_DIR}")
        return

    if args.plots_only and METRICS_JSON_PATH.exists():
        payload = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
        plot_p01_overview(raw_df, payload["descriptive_stats"])
        plot_p04_mvi_comparison(payload["mvi_comparison"])
        print("Charts p01 and p04 updated.")
        return

    print("2/5 Computing descriptive statistics...")
    desc_stats = compute_descriptive_stats(raw_df, train_idx)

    print("3/5 Running MVI benchmark (Simple vs. KNN vs. MICE)...")
    mvi_results = evaluate_all_mvi_methods(raw_df, train_idx, test_idx)

    print("4/5 Running Raw vs. Processed ablation experiment...")
    raw_vs_proc = run_raw_vs_processed_experiment(raw_df, train_idx, test_idx)

    payload = {
        "dataset": {
            "rows": int(len(raw_df)),
            "raw_columns": int(raw_df.shape[1]),
            "clean_features": 42,
            "encoded_features": 154,
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "class_0_count": int((df_bin[config.TARGET] == 0).sum()),
            "class_1_count": int((df_bin[config.TARGET] == 1).sum()),
            "imbalance_ratio": 7.96,
        },
        "descriptive_stats": desc_stats,
        "mvi_comparison": mvi_results,
        "raw_vs_processed": raw_vs_proc,
    }
    METRICS_JSON_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print("5/5 Generating presentation charts (300 DPI)...")
    plot_p01_overview(raw_df, desc_stats)
    plot_p02_boxplots(raw_df, train_idx)
    plot_p03_scatter_and_risk(raw_df)
    plot_p04_mvi_comparison(mvi_results)
    plot_p05_raw_vs_processed(raw_vs_proc)
    print(f"Done! JSON written to: {METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()
