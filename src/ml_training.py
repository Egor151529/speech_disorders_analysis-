
from time import perf_counter

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from src.ml_preparation import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_ml_data,
    build_preprocessor,
    get_cv,
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "ml_results"
)


def build_models():
    return {
        "logistic_regression": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale=True),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]),

        "random_forest": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale=False),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]),

        "svm_rbf": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale=True),
            ),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                ),
            ),
        ]),
    }


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    X, y, groups, feature_columns = load_ml_data()

    cv = get_cv()

    fold_results = []
    prediction_results = []

    print("\n========== ML TRAINING ==========")

    print(f"Samples: {len(X)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Classes: {y.nunique()}")
    print(f"Speakers: {groups.nunique()}")
    print("Validation: Leave-One-Speaker-Out")

    total_start = perf_counter()

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_speakers = sorted(
            groups.iloc[train_idx].unique()
        )

        test_speakers = sorted(
            groups.iloc[test_idx].unique()
        )

        if set(train_speakers) & set(test_speakers):
            raise ValueError("Speaker leakage detected")

        test_speaker = test_speakers[0]

        print(f"\n========== FOLD {fold} ==========")

        print(f"Train speakers: {train_speakers}")
        print(f"Test speaker: {test_speaker}")
        print(f"Train samples: {len(train_idx)}")
        print(f"Test samples: {len(test_idx)}")

        models = build_models()

        for model_name, model in models.items():
            print(f"\nTraining: {model_name}")

            start = perf_counter()

            model.fit(X_train, y_train)

            training_time = perf_counter() - start

            start = perf_counter()

            y_pred = model.predict(X_test)

            prediction_time = perf_counter() - start

            metrics = calculate_metrics(
                y_test,
                y_pred,
            )

            fold_results.append({
                "model": model_name,
                "fold": fold,
                "test_speaker": test_speaker,
                "train_speakers": ",".join(
                    train_speakers
                ),
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                **metrics,
                "training_time_sec": training_time,
                "prediction_time_sec": prediction_time,
            })

            predictions = pd.DataFrame({
                "model": model_name,
                "fold": fold,
                "row_index": X_test.index,
                "speaker_id": groups.iloc[
                    test_idx
                ].to_numpy(),
                "y_true": y_test.to_numpy(),
                "y_pred": y_pred,
            })

            predictions["correct"] = (
                predictions["y_true"]
                == predictions["y_pred"]
            )

            prediction_results.append(predictions)

            print(
                f"Accuracy: "
                f"{metrics['accuracy']:.4f}"
            )

            print(
                f"Macro F1: "
                f"{metrics['f1_macro']:.4f}"
            )

            print(
                f"Training time: "
                f"{training_time:.2f} sec"
            )

    fold_df = pd.DataFrame(fold_results)

    predictions_df = pd.concat(
        prediction_results,
        ignore_index=True,
    )

    expected_predictions = len(X) * 3

    if len(predictions_df) != expected_predictions:
        raise ValueError(
            "Unexpected number of predictions"
        )

    if predictions_df.duplicated(
        subset=["model", "row_index"]
    ).any():
        raise ValueError(
            "Duplicate out-of-fold predictions"
        )

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "training_time_sec",
        "prediction_time_sec",
    ]

    summary_df = (
        fold_df
        .groupby("model")[metric_columns]
        .agg(["mean", "std"])
    )

    summary_df.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary_df.columns
    ]

    summary_df = (
        summary_df
        .reset_index()
        .sort_values(
            "f1_macro_mean",
            ascending=False,
        )
    )

    fold_df.to_csv(
        OUTPUT_DIR / "ml_fold_metrics.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "ml_predictions.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "ml_model_summary.csv",
        index=False,
    )

    print("\n========== FOLD RESULTS ==========")

    print(
        fold_df[
            [
                "model",
                "test_speaker",
                "accuracy",
                "f1_macro",
                "training_time_sec",
            ]
        ].to_string(index=False)
    )

    print("\n========== MODEL SUMMARY ==========")

    print(
        summary_df[
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "f1_macro_mean",
                "f1_macro_std",
            ]
        ].to_string(index=False)
    )

    print("\n========== OUTPUT VALIDATION ==========")

    print(f"Training runs: {len(fold_df)}")
    print(f"Predictions: {len(predictions_df)}")
    print("Duplicate predictions: 0")

    total_time = perf_counter() - total_start

    print(f"Total time: {total_time:.2f} sec")

    print("\n========== TRAINING COMPLETED ==========")
    print(f"Reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
