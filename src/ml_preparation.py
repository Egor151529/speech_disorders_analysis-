
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "prepared_features"
)

DATA_PATH = DATA_DIR / "features_all.csv"
FEATURES_PATH = DATA_DIR / "feature_columns.json"

TARGET_COLUMN = "method"
GROUP_COLUMN = "speaker_id"

RANDOM_STATE = 42

EXPECTED_CLASSES = {
    "baseline",
    "spectral_gating",
    "spectral_subtraction",
}


def load_ml_data():
    df = pd.read_csv(DATA_PATH)

    with open(FEATURES_PATH, encoding="utf-8") as file:
        feature_columns = json.load(file)

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate feature columns")

    forbidden_columns = {
        "speaker_id",
        "session",
        "file_id",
        "relative_path",
        "final_path",
        "microphone",
        "gender",
        "diagnosis",
        "method",
    }

    leaked_columns = forbidden_columns.intersection(
        feature_columns
    )

    if leaked_columns:
        raise ValueError(
            f"Forbidden features: {leaked_columns}"
        )

    missing_columns = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[[TARGET_COLUMN, GROUP_COLUMN]].isna().any().any():
        raise ValueError("Missing target or group values")

    X = df[feature_columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = df[TARGET_COLUMN].astype(str)
    groups = df[GROUP_COLUMN].astype(str)

    if set(y.unique()) != EXPECTED_CLASSES:
        raise ValueError("Unexpected target classes")

    if groups.nunique() < 2:
        raise ValueError("Not enough speakers")

    return X, y, groups, feature_columns


def build_preprocessor(scale=True):
    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
    ]

    if scale:
        steps.append(
            ("scaler", StandardScaler())
        )

    return Pipeline(steps)


def get_cv():
    return LeaveOneGroupOut()


def main():
    X, y, groups, feature_columns = load_ml_data()

    print("\n========== ML PREPARATION ==========")

    print(f"Samples: {len(X)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Classes: {y.nunique()}")
    print(f"Speakers: {groups.nunique()}")
    print(f"Missing values: {X.isna().sum().sum()}")

    print("\n========== CLASS DISTRIBUTION ==========")

    print(y.value_counts().to_string())

    print("\n========== SPEAKER DISTRIBUTION ==========")

    print(groups.value_counts().to_string())

    print("\n========== LOSO VALIDATION ==========")

    cv = get_cv()

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_speakers = set(groups.iloc[train_idx])
        test_speakers = set(groups.iloc[test_idx])

        overlap = train_speakers & test_speakers

        if overlap:
            raise ValueError(
                f"Speaker leakage: {overlap}"
            )

        if set(y_train.unique()) != EXPECTED_CLASSES:
            raise ValueError("Missing training classes")

        if set(y_test.unique()) != EXPECTED_CLASSES:
            raise ValueError("Missing test classes")

        preprocessor = build_preprocessor()

        X_train_processed = preprocessor.fit_transform(
            X_train
        )

        X_test_processed = preprocessor.transform(
            X_test
        )

        train_valid = np.isfinite(
            X_train_processed
        ).all()

        test_valid = np.isfinite(
            X_test_processed
        ).all()

        if not train_valid or not test_valid:
            raise ValueError(
                "Non-finite values after preprocessing"
            )

        print(f"\nFold {fold}")

        print(
            f"Train speakers: "
            f"{sorted(train_speakers)}"
        )

        print(
            f"Test speakers: "
            f"{sorted(test_speakers)}"
        )

        print(f"Train samples: {len(train_idx)}")
        print(f"Test samples: {len(test_idx)}")

        print(
            f"Train shape: "
            f"{X_train_processed.shape}"
        )

        print(
            f"Test shape: "
            f"{X_test_processed.shape}"
        )

        print(f"Speaker leakage: {bool(overlap)}")
        print(f"Train values valid: {train_valid}")
        print(f"Test values valid: {test_valid}")

    print("\n========== PREPARATION COMPLETED ==========")


if __name__ == "__main__":
    main()
