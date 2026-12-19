"""Preprocessing pipeline for Stroke Prediction Dataset.

All stateful transformations (median imputation, robust scaling, one-hot encoding)
are encapsulated inside a scikit-learn ColumnTransformer so they are fit strictly
on training folds, preventing data leakage.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data_loader import (
    ALL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COL,
    NUMERIC_FEATURES,
    TARGET_COL,
)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leak-free cleaning steps before train/test split.

    Steps:
    1. Drop the non-informative identifier column (`id`).
    2. Remove the single rare record with `gender == 'Other'` (1 out of 5,110 rows)
       so stratified CV splits do not encounter an unseen single-sample category.
    """
    cleaned = df.copy()
    if ID_COL in cleaned.columns:
        cleaned = cleaned.drop(columns=[ID_COL])

    if "gender" in cleaned.columns:
        cleaned = cleaned[cleaned["gender"] != "Other"].reset_index(drop=True)

    return cleaned


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X (in canonical column order) and target y."""
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build leak-free preprocessing ColumnTransformer.

    - Numeric features (`age`, `avg_glucose_level`, `bmi`):
      Median imputation (robust to skewed BMI) + RobustScaler (preserves clinically
      meaningful high glucose / BMI outliers without letting them dominate linear/SVM models).
    - Binary features (`hypertension`, `heart_disease`):
      Most-frequent imputation (pass-through 0/1 values).
    - Categorical features (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`):
      Most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    binary_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("bin", binary_transformer, BINARY_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor
