
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/metadata/acoustic_features.csv"

REPORTS = ROOT / "data/metadata/feature_extraction_analysis"
PLOTS = ROOT / "results/plots/feature_extraction"

METHODS = [
    "baseline",
    "spectral_gating",
    "spectral_subtraction",
]

LABELS = [
    "Baseline",
    "Spectral gating",
    "Spectral subtraction",
]

KEY = "relative_path"

METADATA = [
    "speaker_id",
    "session",
    "file_id",
    "relative_path",
    "method",
    "final_path",
    "microphone",
    "gender",
    "diagnosis",
    "feature_warning",
    "feature_error",
]


def save_report(df, name):
    df.to_csv(
        REPORTS / name,
        index=False,
        encoding="utf-8-sig",
    )


def check_structure(df):
    duplicates = df.duplicated(
        [KEY, "method"],
        keep=False,
    )

    triplets = df.groupby(KEY)["method"].agg(
        rows="size",
        unique_methods="nunique",
        methods=lambda x: set(x),
    )

    invalid = triplets[
        (triplets["rows"] != 3)
        | (triplets["unique_methods"] != 3)
        | triplets["methods"].map(
            lambda x: x != set(METHODS)
        )
    ]

    save_report(
        df.loc[duplicates],
        "duplicate_records.csv",
    )

    save_report(
        invalid.reset_index(),
        "incomplete_triplets.csv",
    )

    print("\n========== STRUCTURE ==========")
    print("Total rows:", len(df))
    print("Unique recordings:", df[KEY].nunique())
    print("Duplicate rows:", duplicates.sum())
    print("Incomplete triplets:", len(invalid))
    print("Missing recording keys:", df[KEY].isna().sum())

    print("\nRecords by speaker and method:")
    print(
        df.groupby(
            ["speaker_id", "method"]
        ).size().to_string()
    )

    return (
        len(df) == 4290
        and df[KEY].nunique() == 1430
        and not duplicates.any()
        and invalid.empty
        and df[KEY].notna().all()
    )


def analyze_missing(df, features):
    missing = pd.DataFrame({
        "feature": features,
        "missing_count": df[features].isna().sum().values,
        "missing_percent": (
            df[features].isna().mean().values * 100
        ),
    })

    missing = missing.sort_values(
        "missing_percent",
        ascending=False,
    )

    save_report(missing, "missing_values.csv")

    grouped = (
        df.groupby(["speaker_id", "method"])[features]
        .agg(lambda x: x.isna().mean() * 100)
        .reset_index()
    )

    save_report(
        grouped,
        "missing_by_speaker_method.csv",
    )

    print("\n========== MISSING VALUES ==========")
    print(
        missing[missing["missing_count"] > 0]
        .to_string(index=False)
    )

    print(
        "\nJitter/Shimmer missing masks identical:",
        df["jitter_local"].isna().equals(
            df["shimmer_local"].isna()
        ),
    )

    pitch_formants = [
        c for c in features
        if c.startswith("f0_") or "_formant_" in c
    ]

    same_masks = all(
        df[c].isna().equals(df["f0_mean"].isna())
        for c in pitch_formants
    )

    print(
        "F0/Formant missing masks identical:",
        same_masks,
    )

    plot_data = missing[
        missing["missing_count"] > 0
    ].sort_values("missing_percent")

    if not plot_data.empty:
        fig, ax = plt.subplots(figsize=(10, 7))

        ax.barh(
            plot_data["feature"],
            plot_data["missing_percent"],
            color="steelblue",
        )

        ax.set_xlabel("Missing values, %")
        ax.set_title("Missing acoustic features")
        ax.grid(axis="x", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            PLOTS / "missing_values.png",
            dpi=200,
        )
        plt.close(fig)


def check_values(df, features):
    issues = []

    def add_issue(feature, mask, reason):
        mask = mask.fillna(False)

        for idx in df.index[mask]:
            issues.append({
                "relative_path": df.at[idx, KEY],
                "speaker_id": df.at[idx, "speaker_id"],
                "method": df.at[idx, "method"],
                "feature": feature,
                "value": df.at[idx, feature],
                "reason": reason,
            })

    for feature in features:
        values = df[feature]

        add_issue(
            feature,
            pd.Series(
                np.isinf(values.to_numpy(dtype=float)),
                index=df.index,
            ),
            "infinite_value",
        )

        if feature.endswith("_ratio"):
            add_issue(
                feature,
                (values < -1e-8)
                | (values > 1 + 1e-8),
                "ratio_outside_0_1",
            )

        if (
            feature.endswith("_std")
            or "duration" in feature
            or feature.endswith("_pause_count")
            or feature.endswith("_silence")
            or feature in ["jitter_local", "shimmer_local"]
        ):
            add_issue(
                feature,
                values < -1e-8,
                "negative_nonnegative_feature",
            )

        if feature in [
            "f0_mean", "f0_median",
            "f0_min", "f0_max",
            "f1_formant_mean", "f2_formant_mean",
            "f3_formant_mean", "f4_formant_mean",
        ]:
            add_issue(
                feature,
                values <= 0,
                "nonpositive_frequency",
            )

    add_issue(
        "duration",
        df["duration"] <= 0,
        "nonpositive_recording_duration",
    )

    add_issue(
        "f0_mean",
        (df["f0_mean"] < df["f0_min"] - 1e-8)
        | (df["f0_mean"] > df["f0_max"] + 1e-8),
        "f0_mean_outside_min_max",
    )

    add_issue(
        "f0_median",
        (df["f0_median"] < df["f0_min"] - 1e-8)
        | (df["f0_median"] > df["f0_max"] + 1e-8),
        "f0_median_outside_min_max",
    )

    for prefix in ["energy", "webrtc"]:
        feature = f"{prefix}_speech_duration"

        add_issue(
            feature,
            df[feature] > df["duration"] + 0.05,
            "speech_duration_exceeds_recording",
        )

    issues_df = pd.DataFrame(
        issues,
        columns=[
            KEY,
            "speaker_id",
            "method",
            "feature",
            "value",
            "reason",
        ],
    )

    save_report(
        issues_df,
        "invalid_feature_values.csv",
    )

    print("\n========== VALUE VALIDATION ==========")
    print("Value violations:", len(issues_df))

    if not issues_df.empty:
        print(
            issues_df.groupby(
                ["feature", "reason"]
            ).size().to_string()
        )


def descriptive_statistics(df, features):
    rows = []

    for method in METHODS:
        subset = df[df["method"] == method]

        for feature in features:
            values = (
                subset[feature]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )

            rows.append({
                "method": method,
                "feature": feature,
                "count": len(values),
                "missing": subset[feature].isna().sum(),
                "mean": values.mean(),
                "std": values.std(),
                "median": values.median(),
                "min": values.min(),
                "max": values.max(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
            })

    save_report(
        pd.DataFrame(rows),
        "feature_statistics.csv",
    )


def compare_methods(df, features):
    rows = []

    for feature in features:
        wide = df.pivot(
            index=KEY,
            columns="method",
            values=feature,
        )

        for method in METHODS[1:]:
            paired = (
                wide[["baseline", method]]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )

            baseline = paired["baseline"].astype(float)
            processed = paired[method].astype(float)

            delta = processed - baseline

            scale = (
                baseline.quantile(0.75)
                - baseline.quantile(0.25)
            )

            normalized_change = (
                delta.abs().median() / scale
                if pd.notna(scale) and scale > 1e-12
                else np.nan
            )

            correlation = (
                baseline.corr(processed, method="spearman")
                if len(paired) > 1
                and baseline.nunique() > 1
                and processed.nunique() > 1
                else np.nan
            )

            rows.append({
                "feature": feature,
                "method": method,
                "paired_count": len(paired),
                "mean_delta": delta.mean(),
                "median_delta": delta.median(),
                "median_absolute_delta": delta.abs().median(),
                "mean_absolute_delta": delta.abs().mean(),
                "baseline_iqr": scale,
                "normalized_median_change": normalized_change,
                "spearman_correlation": correlation,
                "missing_appeared": (
                    wide["baseline"].notna()
                    & wide[method].isna()
                ).sum(),
                "missing_disappeared": (
                    wide["baseline"].isna()
                    & wide[method].notna()
                ).sum(),
            })

    result = pd.DataFrame(rows)

    save_report(
        result,
        "paired_feature_comparison.csv",
    )

    summary = (
        result.groupby("method")
        .agg(
            median_spearman=(
                "spearman_correlation", "median"
            ),
            median_normalized_change=(
                "normalized_median_change", "median"
            ),
            features_with_correlation=(
                "spearman_correlation", "count"
            ),
            features_with_normalized_change=(
                "normalized_median_change", "count"
            ),
        )
        .reset_index()
    )

    save_report(
        summary,
        "method_stability_summary.csv",
    )

    print("\n========== FEATURE STABILITY ==========")
    print(summary.to_string(index=False))

    return result


def plot_distributions(df):
    groups = {
        "voice_features": [
            "f0_mean",
            "f0_std",
            "jitter_local",
            "shimmer_local",
            "hnr_mean",
            "praat_voiced_ratio",
        ],
        "formant_features": [
            "f1_formant_mean",
            "f2_formant_mean",
            "f3_formant_mean",
            "f4_formant_mean",
        ],
        "spectral_features": [
            "spectral_centroid_mean",
            "spectral_bandwidth_mean",
            "spectral_rolloff_mean",
            "spectral_flatness_mean",
            "spectral_entropy_mean",
            "zcr_mean",
        ],
        "energy_features": [
            "rms_mean",
            "rms_std",
            "intensity_mean",
            "intensity_std",
        ],
    }

    for name, features in groups.items():
        fig, axes = plt.subplots(
            (len(features) + 1) // 2,
            2,
            figsize=(12, 3.8 * ((len(features) + 1) // 2)),
        )

        axes = np.asarray(axes).ravel()

        for ax, feature in zip(axes, features):
            values = [
                df.loc[df["method"] == method, feature]
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                .to_numpy(dtype=float)
                for method in METHODS
            ]

            ax.boxplot(values, showfliers=True)
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(LABELS, rotation=12)
            ax.set_title(feature)
            ax.grid(axis="y", alpha=0.25)

        for ax in axes[len(features):]:
            ax.set_visible(False)

        fig.tight_layout()
        fig.savefig(PLOTS / f"{name}.png", dpi=200)
        plt.close(fig)


def plot_mfcc(df):
    fig, axes = plt.subplots(
        3, 1, figsize=(12, 12)
    )

    for ax, prefix in zip(
        axes,
        ["mfcc", "mfcc_delta", "mfcc_delta2"],
    ):
        columns = [
            f"{prefix}_{i:02d}_mean"
            for i in range(1, 14)
        ]

        for method, label in zip(METHODS, LABELS):
            values = (
                df.loc[df["method"] == method, columns]
                .replace([np.inf, -np.inf], np.nan)
                .median()
                .to_numpy()
            )

            ax.plot(
                range(1, 14),
                values,
                marker="o",
                label=label,
            )

        ax.set_title(prefix.upper())
        ax.set_xlabel("Coefficient")
        ax.set_ylabel("Median coefficient mean")
        ax.set_xticks(range(1, 14))
        ax.legend()
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOTS / "mfcc_profiles.png", dpi=200)
    plt.close(fig)


def plot_stability(result):
    features = [
        "f0_mean",
        "f0_std",
        "jitter_local",
        "shimmer_local",
        "hnr_mean",
        "f1_formant_mean",
        "f2_formant_mean",
        "f3_formant_mean",
        "f4_formant_mean",
        "spectral_centroid_mean",
        "spectral_flatness_mean",
        "rms_mean",
        "energy_speech_ratio",
        "webrtc_speech_ratio",
    ]

    wide = (
        result.pivot(
            index="feature",
            columns="method",
            values="spearman_correlation",
        )
        .reindex(features)
        .reindex(columns=METHODS[1:])
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    matrix = np.ma.masked_invalid(
        wide.to_numpy(dtype=float)
    )

    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("lightgray")

    image = ax.imshow(
        matrix,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(LABELS[1:])
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features)

    for i in range(len(features)):
        for j in range(2):
            value = wide.iloc[i, j]

            ax.text(
                j, i,
                f"{value:.3f}" if pd.notna(value) else "N/A",
                ha="center",
                va="center",
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation",
    )

    ax.set_title("Feature stability relative to baseline")

    fig.tight_layout()
    fig.savefig(
        PLOTS / "feature_stability.png",
        dpi=200,
    )
    plt.close(fig)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT)

    features = [
        c for c in df.columns
        if c not in METADATA
    ]

    for feature in features:
        if pd.api.types.is_bool_dtype(df[feature]):
            df[feature] = df[feature].astype(int)
        else:
            df[feature] = pd.to_numeric(
                df[feature],
                errors="raise",
            )

    print("========== FEATURE EXTRACTION ANALYSIS ==========")
    print("Dataset shape:", df.shape)
    print("Feature count:", len(features))
    print("Rows with errors:", df["feature_error"].notna().sum())
    print("Rows with warnings:", df["feature_warning"].notna().sum())

    structure_ok = check_structure(df)

    analyze_missing(df, features)
    check_values(df, features)
    descriptive_statistics(df, features)

    if not structure_ok:
        raise ValueError(
            "Invalid dataset structure. "
            "See structure reports before paired analysis."
        )

    result = compare_methods(df, features)

    plot_distributions(df)
    plot_mfcc(df)
    plot_stability(result)

    print("\n========== ANALYSIS COMPLETED ==========")
    print("Reports:", REPORTS)
    print("Plots:", PLOTS)


if __name__ == "__main__":
    main()
