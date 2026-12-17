
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "ml_results"
)

OUTPUT_DIR = INPUT_DIR / "evaluation"

PLOTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "plots"
    / "machine_learning"
)

CLASSES = [
    "baseline",
    "spectral_gating",
    "spectral_subtraction",
]

CLASS_LABELS = [
    "Baseline",
    "Spectral gating",
    "Spectral subtraction",
]

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm_rbf": "SVM (RBF)",
}


def save_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def evaluate_predictions(predictions):
    class_results = []
    confusion_results = []

    for model_name in MODEL_NAMES:
        model_df = predictions[
            predictions["model"] == model_name
        ]

        speaker_matrices = []

        for speaker, speaker_df in model_df.groupby(
            "speaker_id"
        ):
            y_true = speaker_df["y_true"]
            y_pred = speaker_df["y_pred"]

            report = classification_report(
                y_true,
                y_pred,
                labels=CLASSES,
                output_dict=True,
                zero_division=0,
            )

            for class_name in CLASSES:
                metrics = report[class_name]

                class_results.append({
                    "model": model_name,
                    "speaker_id": speaker,
                    "class": class_name,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1-score"],
                    "support": metrics["support"],
                })

            matrix = confusion_matrix(
                y_true,
                y_pred,
                labels=CLASSES,
                normalize="true",
            )

            speaker_matrices.append(matrix)

        balanced_matrix = np.mean(
            speaker_matrices,
            axis=0,
        )

        for i, true_class in enumerate(CLASSES):
            for j, predicted_class in enumerate(CLASSES):
                confusion_results.append({
                    "model": model_name,
                    "true_class": true_class,
                    "predicted_class": predicted_class,
                    "proportion": balanced_matrix[i, j],
                })

        fig, ax = plt.subplots(figsize=(7, 6))

        display = ConfusionMatrixDisplay(
            confusion_matrix=balanced_matrix,
            display_labels=CLASS_LABELS,
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            values_format=".3f",
            colorbar=True,
            xticks_rotation=20,
        )

        display.im_.set_clim(0, 1)

        ax.set_title(
            f"{MODEL_NAMES[model_name]}\n"
            "Speaker-balanced confusion matrix"
        )

        save_figure(
            fig,
            f"confusion_matrix_{model_name}.png",
        )

    class_df = pd.DataFrame(class_results)

    confusion_df = pd.DataFrame(
        confusion_results
    )

    class_summary = (
        class_df
        .groupby(["model", "class"])[
            ["precision", "recall", "f1_score"]
        ]
        .agg(["mean", "std"])
    )

    class_summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in class_summary.columns
    ]

    class_summary = class_summary.reset_index()

    class_df.to_csv(
        OUTPUT_DIR / "ml_class_metrics_by_speaker.csv",
        index=False,
    )

    class_summary.to_csv(
        OUTPUT_DIR / "ml_class_metrics_summary.csv",
        index=False,
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "ml_confusion_matrices.csv",
        index=False,
    )

    return class_summary, confusion_df


def plot_model_comparison(summary):
    summary = summary.set_index("model").loc[
        list(MODEL_NAMES)
    ]

    x = np.arange(len(summary))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10, 6))

    accuracy_bars = ax.bar(
        x - width / 2,
        summary["accuracy_mean"],
        width,
        yerr=summary["accuracy_std"],
        capsize=5,
        label="Accuracy",
    )

    f1_bars = ax.bar(
        x + width / 2,
        summary["f1_macro_mean"],
        width,
        yerr=summary["f1_macro_std"],
        capsize=5,
        label="Macro F1",
    )

    ax.bar_label(
        accuracy_bars,
        fmt="%.3f",
        padding=3,
    )

    ax.bar_label(
        f1_bars,
        fmt="%.3f",
        padding=3,
    )

    ax.axhline(
        1 / 3,
        linestyle="--",
        color="gray",
        label="Uniform random reference",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_NAMES.values())

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Machine learning model comparison")

    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    save_figure(
        fig,
        "ml_model_comparison.png",
    )


def plot_speaker_comparison(fold_metrics):
    pivot = fold_metrics.pivot(
        index="test_speaker",
        columns="model",
        values="f1_macro",
    )

    pivot = pivot[list(MODEL_NAMES)]

    pivot = pivot.rename(
        columns=MODEL_NAMES
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.75,
    )

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Test speaker")
    ax.set_ylabel("Macro F1")
    ax.set_title("Model performance by speaker")

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    ax.grid(axis="y", alpha=0.25)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
            fontsize=9,
        )

    save_figure(
        ax.figure,
        "ml_speaker_comparison.png",
    )


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = pd.read_csv(
        INPUT_DIR / "ml_predictions.csv"
    )

    fold_metrics = pd.read_csv(
        INPUT_DIR / "ml_fold_metrics.csv"
    )

    summary = pd.read_csv(
        INPUT_DIR / "ml_model_summary.csv"
    )

    print("\n========== ML EVALUATION ==========")

    print(f"Predictions: {len(predictions)}")
    print(f"Models: {predictions['model'].nunique()}")
    print(f"Speakers: {predictions['speaker_id'].nunique()}")

    if predictions.duplicated(
        subset=["model", "row_index"]
    ).any():
        raise ValueError("Duplicate predictions")

    if set(predictions["model"]) != set(MODEL_NAMES):
        raise ValueError("Unexpected models")

    if not predictions["y_true"].isin(CLASSES).all():
        raise ValueError("Unexpected true classes")

    if not predictions["y_pred"].isin(CLASSES).all():
        raise ValueError("Unexpected predicted classes")

    class_summary, confusion_df = evaluate_predictions(
        predictions
    )

    plot_model_comparison(summary)
    plot_speaker_comparison(fold_metrics)

    print("\n========== MODEL COMPARISON ==========")

    print(
        summary[
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "f1_macro_mean",
                "f1_macro_std",
            ]
        ].to_string(index=False)
    )

    print("\n========== CLASS METRICS ==========")

    print(
        class_summary[
            [
                "model",
                "class",
                "precision_mean",
                "recall_mean",
                "f1_score_mean",
            ]
        ].to_string(index=False)
    )

    print("\n========== CONFUSION MATRICES ==========")

    for model_name in MODEL_NAMES:
        matrix = (
            confusion_df[
                confusion_df["model"] == model_name
            ]
            .pivot(
                index="true_class",
                columns="predicted_class",
                values="proportion",
            )
            .reindex(
                index=CLASSES,
                columns=CLASSES,
            )
        )

        print(f"\n{model_name}")

        print(
            matrix.round(4).to_string()
        )

    best_model = summary.sort_values(
        "f1_macro_mean",
        ascending=False,
    ).iloc[0]

    print("\n========== BEST MODEL ==========")

    print(f"Model: {best_model['model']}")
    print(f"Accuracy: {best_model['accuracy_mean']:.4f}")
    print(f"Macro F1: {best_model['f1_macro_mean']:.4f}")

    print("\n========== EVALUATION COMPLETED ==========")

    print(f"Reports: {OUTPUT_DIR}")
    print(f"Plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
