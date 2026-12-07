"""Phase 1: Programmatic validation of mandatory dataset lower-bound limits.

Checks (Section 2.1 and 2.3)
----------------------------
1. Row count          >= 20,000
2. Feature count      >= 20
3. Categorical ratio  >= 30%
4. Class imbalance    >= 1:3  (Class 1: '<30', Class 0: others)
"""

import pandas as pd

from src import config
from src.data_loader import add_binary_target, load_raw_data


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature columns excluding identifier and target columns."""
    excluded = set(config.ID_COLUMNS) | {config.TARGET_RAW, config.TARGET}
    return [col for col in df.columns if col not in excluded]


def get_categorical_columns(df: pd.DataFrame, features: list) -> list:
    """Identify string/object and nominal ID-code features as categorical."""
    text_cols = [
        col for col in features if not pd.api.types.is_numeric_dtype(df[col])
    ]
    code_cols = [c for c in config.NOMINAL_CODE_COLUMNS if c in features]
    return text_cols + code_cols


def check_constraints(df: pd.DataFrame) -> pd.DataFrame:
    """Verify all four mandatory lower bounds and return summary DataFrame."""
    df = add_binary_target(df)
    features = get_feature_columns(df)
    categorical = get_categorical_columns(df, features)

    n_rows = len(df)
    n_features = len(features)
    cat_ratio = len(categorical) / n_features

    class_counts = df[config.TARGET].value_counts()
    imbalance = class_counts.max() / class_counts.min()

    rows = [
        ("Row Count", n_rows, f">= {config.MIN_ROWS:,}",
         n_rows >= config.MIN_ROWS),
        ("Feature Count", n_features, f">= {config.MIN_FEATURES}",
         n_features >= config.MIN_FEATURES),
        ("Categorical Ratio", f"{cat_ratio:.1%}",
         f">= {config.MIN_CATEGORICAL_RATIO:.0%}",
         cat_ratio >= config.MIN_CATEGORICAL_RATIO),
        ("Imbalance (Class 1 : Class 0)", f"1:{imbalance:.2f}",
         f">= 1:{config.MIN_IMBALANCE_RATIO:.0f}",
         imbalance >= config.MIN_IMBALANCE_RATIO),
    ]
    return pd.DataFrame(
        rows, columns=["Criterion", "Value", "Requirement", "Passed"]
    )


def main() -> None:
    """Run validation and print formatted report."""
    df = load_raw_data()
    report = check_constraints(df)
    print(report.to_string(index=False))

    assert report["Passed"].all(), "At least one constraint failed!"
    print("\nAll four mandatory constraints passed.")


if __name__ == "__main__":
    main()
