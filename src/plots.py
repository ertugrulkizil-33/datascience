"""Phase 5: Six Mandatory Diagnostic and Comparative Visualizations.

Specification mapping (Section 2.4, Section 2.5, Section 3 - Student 3):
1. 01_missingness_heatmap_dendrogram.png: missingno nullity correlation
   heatmap and hierarchical clustering dendrogram.
2. 02_real_vs_synthetic_distributions.png: Overlaid KDE distributions for top
   continuous features across Real, SMOTE, and CTGAN samples.
3. 03_correlation_difference_matrix.png: |Corr_Real - Corr_Synthetic| heatmaps
   proving structural correlation preservation.
4. 04_tabnet_masks_vs_gbdt_importance.png: TabNet sparse sequential attention
   masks alongside LightGBM global feature importances.
5. 05_combined_roc_and_pr_curves.png: Combined multi-model ROC-AUC and
   Precision-Recall curves across Perceptron, LightGBM, and TabNet.
6. 06_normalized_confusion_matrix_grid.png: Side-by-side row-normalized
   confusion matrices for all three models.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config

FIGURES_DIR = config.FIGURES_DIR
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def _ensure_figures_dir() -> Path:
    """Ensure the output figures directory exists and return its Path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


# =========================================================================
# 1. Mandatory Plot 1: Missingness Heatmap and Dendrogram
# =========================================================================
def plot_missingness_patterns(
    df_missing: pd.DataFrame,
    save_path: Path = None,
) -> plt.Figure:
    """Plot missingno nullity correlation heatmap and clustering dendrogram."""
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "01_missingness_heatmap_dendrogram.png"
    )

    missing_cols = df_missing.columns[df_missing.isna().sum() > 0]
    df_sub = df_missing[missing_cols]

    fig = plt.figure(figsize=(16, 7), dpi=300)
    ax1 = fig.add_subplot(1, 2, 1)
    msno.heatmap(
        df_sub,
        ax=ax1,
        fontsize=9,
        cmap="coolwarm",
        cbar=True,
    )
    ax1.set_title(
        "(A) Missingness Correlation Heatmap (Nullity Correlation)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    ax2 = fig.add_subplot(1, 2, 2)
    msno.dendrogram(
        df_sub,
        ax=ax2,
        fontsize=9,
        orientation="top",
    )
    ax2.set_title(
        "(B) Missingness Pattern Hierarchical Clustering Dendrogram",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    plt.suptitle(
        "Mandatory Figure 1: Missing Value Patterns & Co-Missingness Analysis",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 2. Mandatory Plot 2: Real vs. Synthetic (SMOTE & CTGAN) Distributions
# =========================================================================
def plot_real_vs_synthetic_distributions(
    X_real_pos: pd.DataFrame,
    X_syn_smote: pd.DataFrame,
    X_syn_ctgan: pd.DataFrame,
    features: list[str] = None,
    save_path: Path = None,
) -> plt.Figure:
    """Compare overlaid KDE distributions across Real Positive, SMOTE,
    and CTGAN synthetic samples for top continuous clinical features.
    """
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "02_real_vs_synthetic_distributions.png"
    )

    if features is None:
        features = [
            "num_lab_procedures",
            "num_medications",
            "time_in_hospital",
            "number_diagnoses",
            "num_procedures",
            "number_inpatient",
        ]
    avail_features = [f for f in features if f in X_real_pos.columns][:6]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=300)
    axes = axes.flatten()

    for idx, col in enumerate(avail_features):
        ax = axes[idx]
        sns.kdeplot(
            X_real_pos[col],
            ax=ax,
            color="#1f77b4",
            label="Real Positive",
            linewidth=2.2,
            fill=True,
            alpha=0.15,
        )
        sns.kdeplot(
            X_syn_smote[col],
            ax=ax,
            color="#2ca02c",
            label="SMOTE Synthetic",
            linewidth=1.8,
            linestyle="--",
        )
        sns.kdeplot(
            X_syn_ctgan[col],
            ax=ax,
            color="#d62728",
            label="CTGAN Synthetic",
            linewidth=1.8,
            linestyle=":",
        )
        ax.set_title(f"Feature: {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Standardized Value", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    for idx in range(len(avail_features), len(axes)):
        fig.delaxes(axes[idx])

    plt.suptitle(
        "Mandatory Figure 2: Real vs. Synthetic (SMOTE & CTGAN) "
        "Distribution Comparison",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 3. Mandatory Plot 3: Correlation Difference Matrix
# =========================================================================
def plot_correlation_difference_matrix(
    X_real_pos: pd.DataFrame,
    X_syn_smote: pd.DataFrame,
    X_syn_ctgan: pd.DataFrame,
    features: list[str] = None,
    save_path: Path = None,
) -> plt.Figure:
    """Visualize |Corr_Real - Corr_Synthetic| heatmaps for SMOTE and CTGAN."""
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "03_correlation_difference_matrix.png"
    )

    if features is None:
        features = [
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]
    cols = [c for c in features if c in X_real_pos.columns]

    corr_real = X_real_pos[cols].corr()
    corr_smote = X_syn_smote[cols].corr()
    corr_ctgan = X_syn_ctgan[cols].corr()

    diff_smote = (corr_real - corr_smote).abs()
    diff_ctgan = (corr_real - corr_ctgan).abs()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=300)

    triu_idx = np.triu_indices_from(diff_smote, k=1)
    mae_smote = float(diff_smote.values[triu_idx].mean())
    mae_ctgan = float(diff_ctgan.values[triu_idx].mean())

    sns.heatmap(
        diff_smote,
        ax=ax1,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=0.35,
        cbar_kws={"label": "|Δ Correlation|"},
    )
    ax1.set_title(
        f"(A) |Corr_Real - Corr_SMOTE|\n"
        f"Mean Absolute Error (MAE): {mae_smote:.3f}",
        fontsize=11,
        fontweight="bold",
    )

    sns.heatmap(
        diff_ctgan,
        ax=ax2,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=0.35,
        cbar_kws={"label": "|Δ Correlation|"},
    )
    ax2.set_title(
        f"(B) |Corr_Real - Corr_CTGAN|\n"
        f"Mean Absolute Error (MAE): {mae_ctgan:.3f}",
        fontsize=11,
        fontweight="bold",
    )

    plt.suptitle(
        "Mandatory Figure 3: Structural Correlation Difference Matrix "
        "(|Corr_Real - Corr_Synthetic|)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 4. Mandatory Plot 4: TabNet Attention Masks vs. GBDT Feature Importance
# =========================================================================
def plot_tabnet_masks_vs_gbdt_importance(
    tabnet_step_masks_df: pd.DataFrame,
    gbdt_feat_imp_df: pd.DataFrame,
    top_n: int = 12,
    save_path: Path = None,
) -> plt.Figure:
    """Compare TabNet sequential sparse attention masks with LightGBM global
    feature importances aligned row-for-row.
    """
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "04_tabnet_masks_vs_gbdt_importance.png"
    )

    top_features = list(gbdt_feat_imp_df["Feature"].head(top_n))

    idx_s = pd.Series(
        tabnet_step_masks_df.index, index=tabnet_step_masks_df.index
    )
    rows = {}
    for feat in top_features:
        if feat in tabnet_step_masks_df.index:
            rows[feat] = tabnet_step_masks_df.loc[feat]
        else:
            mask = idx_s.str.startswith(f"{feat}_") | (idx_s == feat)
            sub = tabnet_step_masks_df.loc[mask]
            if not sub.empty:
                rows[feat] = sub.sum(axis=0)

    avail_top = list(rows.keys())
    tabnet_sub = pd.DataFrame.from_dict(rows, orient="index")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16, 7), dpi=300, gridspec_kw={"width_ratios": [1.1, 1]}
    )

    # Left panel: TabNet step-level attention heatmap
    sns.heatmap(
        tabnet_sub,
        ax=ax1,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        cbar_kws={"label": "Mean Attention Weight"},
    )
    ax1.set_title(
        "(A) TabNet Sequential Decision-Step Attention Masks (Sparse Masks)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Decision Steps", fontsize=10)
    ax1.set_ylabel("Clinical Features", fontsize=10)
    ax1.tick_params(axis="y", labelrotation=0)

    # Right panel: GBDT global feature importances (1-to-1 aligned)
    gbdt_sub = (
        gbdt_feat_imp_df.set_index("Feature")
        .loc[avail_top[::-1]]
        .reset_index()
    )

    y_pos = np.arange(len(gbdt_sub))
    bars = ax2.barh(
        y_pos,
        gbdt_sub["Importance_%"],
        color="#2b5c8f",
        edgecolor="#183654",
        height=0.65,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(gbdt_sub["Feature"], fontsize=9)
    ax2.set_xlabel("GBDT Relative Feature Importance (%)", fontsize=10)
    ax2.set_title(
        "(B) LightGBM (Optuna GBDT) Global Feature Importance",
        fontsize=11,
        fontweight="bold",
    )

    for bar in bars:
        w = bar.get_width()
        ax2.annotate(
            f"{w:.1f}%",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
        )
    ax2.set_xlim(0, max(gbdt_sub["Importance_%"]) * 1.15)

    plt.suptitle(
        "Mandatory Figure 4: TabNet Sparse Attention Masks vs. GBDT "
        "Feature Importance",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 5. Mandatory Plot 5: Combined ROC-AUC and Precision-Recall Curves
# =========================================================================
def plot_combined_roc_and_pr_curves(
    y_test: pd.Series | np.ndarray,
    models_dict: dict,
    save_path: Path = None,
) -> plt.Figure:
    """Plot combined ROC and Precision-Recall curves across all three
    models.
    """
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "05_combined_roc_and_pr_curves.png"
    )

    y_true_arr = np.asarray(y_test, dtype=int)
    prevalence = float(y_true_arr.mean())

    palette = {
        "Perceptron": "#d95f02",
        "GBDT": "#1b9e77",
        "TabNet": "#7570b3",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    # (A) ROC curves
    for name, payload in models_dict.items():
        y_prob = payload["y_prob"]
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob)
        auc_score = payload["metrics"]["ROC_AUC"]

        color = "#333333"
        for key in palette:
            if key in name:
                color = palette[key]
                break

        ax1.plot(
            fpr,
            tpr,
            label=f"{name} (ROC-AUC = {auc_score:.4f})",
            color=color,
            linewidth=2.2,
        )

    ax1.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="#888888",
        linewidth=1.2,
        label="Random Baseline (AUC = 0.5000)",
    )
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.02])
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=10)
    ax1.set_ylabel("True Positive Rate (TPR / Recall)", fontsize=10)
    ax1.set_title(
        "(A) Combined ROC Curves (Receiver Operating Characteristic)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(loc="lower right", fontsize=9, framealpha=0.9)

    # (B) Precision-Recall curves
    for name, payload in models_dict.items():
        y_prob = payload["y_prob"]
        precision, recall, _ = precision_recall_curve(y_true_arr, y_prob)
        pr_auc = payload["metrics"]["PR_AUC"]

        color = "#333333"
        for key in palette:
            if key in name:
                color = palette[key]
                break

        ax2.plot(
            recall,
            precision,
            label=f"{name} (PR-AUC = {pr_auc:.4f})",
            color=color,
            linewidth=2.2,
        )

    ax2.axhline(
        prevalence,
        linestyle="--",
        color="#888888",
        linewidth=1.2,
        label=f"Baseline Prevalence ({prevalence:.1%})",
    )
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.02])
    ax2.set_xlabel("Recall (Sensitivity)", fontsize=10)
    ax2.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax2.set_title(
        "(B) Combined Precision-Recall Curves (Imbalance-Focused)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.suptitle(
        "Mandatory Figure 5: Combined Multi-Model ROC-AUC & Precision-Recall "
        "Curves",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 6. Mandatory Plot 6: Normalized Confusion Matrix Grid
# =========================================================================
def plot_normalized_confusion_matrix_grid(
    models_dict: dict,
    save_path: Path = None,
) -> plt.Figure:
    """Plot row-normalized confusion matrices side by side (1x3 grid)."""
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "06_normalized_confusion_matrix_grid.png"
    )

    n_models = len(models_dict)
    fig, axes = plt.subplots(
        1, n_models, figsize=(6.2 * n_models, 5.4), dpi=300
    )
    if n_models == 1:
        axes = [axes]

    labels = [
        "No / >30d Readmission\n(Class 0)",
        "<30d Readmission\n(Class 1)",
    ]

    for idx, (name, payload) in enumerate(models_dict.items()):
        ax = axes[idx]
        cm_norm = payload["confusion_matrix_norm"]

        cbar_arg = (idx == n_models - 1)
        cbar_kw = (
            {"label": "Normalized Rate"} if idx == n_models - 1 else None
        )

        sns.heatmap(
            cm_norm,
            ax=ax,
            annot=True,
            fmt=".2%",
            annot_kws={"size": 10, "weight": "bold"},
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=labels,
            yticklabels=labels if idx == 0 else False,
            cbar=cbar_arg,
            cbar_kws=cbar_kw,
        )
        macro_f1 = payload["metrics"]["Macro_F1"]
        pr_auc = payload["metrics"]["PR_AUC"]

        ax.set_title(
            f"{name}\nMacro F1: {macro_f1:.4f} | PR-AUC: {pr_auc:.4f}",
            fontsize=10.5,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Predicted Class", fontsize=9.5, labelpad=8)
        ax.tick_params(axis="x", labelrotation=0, labelsize=9)
        if idx == 0:
            ax.set_ylabel("True Class", fontsize=9.5, labelpad=8)
            ax.tick_params(axis="y", labelrotation=0, labelsize=9)
        else:
            ax.set_ylabel("")

    plt.suptitle(
        "Mandatory Figure 6: Normalized Confusion Matrices "
        "(Confusion Matrix Grid)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.subplots_adjust(wspace=0.18)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig


# =========================================================================
# 7. Supplementary Plot: TabNet Training & Validation Loss Curves
# =========================================================================
def plot_tabnet_loss_curves(
    tabnet_history: dict,
    save_path: Path = None,
) -> plt.Figure:
    """Plot TabNet training/validation loss curves and validation ROC-AUC."""
    _ensure_figures_dir()
    out_path = save_path or (
        FIGURES_DIR / "07_tabnet_training_loss_curves.png"
    )

    hist = (
        tabnet_history.history
        if hasattr(tabnet_history, "history")
        else tabnet_history
    )

    epochs = range(1, len(hist["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    ax1.plot(
        epochs,
        hist["loss"],
        label="Train Loss",
        color="#1f77b4",
        linewidth=2.0,
    )
    val_loss_key = None
    for k in hist:
        if "loss" in k and k != "loss":
            val_loss_key = k
            break
    if val_loss_key:
        ax1.plot(
            epochs,
            hist[val_loss_key],
            label="Validation Loss",
            color="#ff7f0e",
            linewidth=2.0,
            linestyle="--",
        )
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.set_title(
        "(A) Epoch-wise Loss Curves (Loss Optimization)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.legend(loc="upper right", fontsize=9)

    val_auc_key = None
    for k in hist:
        if "auc" in k.lower():
            val_auc_key = k
            break

    if val_auc_key:
        ax2.plot(
            epochs,
            hist[val_auc_key],
            label=f"Validation AUC ({val_auc_key})",
            color="#2ca02c",
            linewidth=2.0,
        )
        ax2.set_xlabel("Epoch", fontsize=10)
        ax2.set_ylabel("ROC-AUC Score", fontsize=10)
        ax2.set_title(
            "(B) Epoch-wise Validation Performance (Validation AUC)",
            fontsize=11,
            fontweight="bold",
        )
        ax2.legend(loc="lower right", fontsize=9)
    else:
        ax2.set_visible(False)

    plt.suptitle(
        "TabNet Deep Learning Training & Loss Curve Optimization",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig
