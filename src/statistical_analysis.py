
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    ROOT / "data" / "metadata" / "prepared_features"
)

OUTPUT_DIR = (
    ROOT / "data" / "metadata" / "statistical_analysis"
)

BASELINE = "baseline"

METHODS = [
    "spectral_gating",
    "spectral_subtraction",
]

ALPHA = 0.05
MIN_PAIRS = 10


def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)

    valid = np.isfinite(p_values)
    p = p_values[valid]

    if len(p) == 0:
        return adjusted

    order = np.argsort(p)
    sorted_p = p[order]

    n = len(sorted_p)

    corrected = (
        sorted_p * n / np.arange(1, n + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(corrected, 0, 1)

    restored = np.empty(n)
    restored[order] = corrected

    adjusted[valid] = restored

    return adjusted


def rank_biserial(differences):
    differences = np.asarray(
        differences,
        dtype=float
    )

    differences = differences[
        differences != 0
    ]

    if len(differences) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(differences),
        method="average"
    )

    positive = ranks[differences > 0].sum()
    negative = ranks[differences < 0].sum()

    return float(
        (positive - negative)
        / (positive + negative)
    )


def effect_category(effect):
    if not np.isfinite(effect):
        return "undefined"

    value = abs(effect)

    if value < 0.1:
        return "negligible"

    if value < 0.3:
        return "small"

    if value < 0.5:
        return "medium"

    return "large"


def compare_feature(
    baseline,
    processed,
    feature,
    run_test=True
):
    x = baseline[feature].to_numpy(dtype=float)
    y = processed[feature].to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    differences = y - x

    n_pairs = len(differences)

    result = {
        "n_total": len(valid),
        "n_pairs": n_pairs,
        "n_missing_pairs": len(valid) - n_pairs,
        "n_nonzero_pairs": int(
            np.count_nonzero(differences)
        ),
        "baseline_median": np.nan,
        "processed_median": np.nan,
        "median_difference": np.nan,
        "median_absolute_difference": np.nan,
        "difference_q25": np.nan,
        "difference_q75": np.nan,
        "wilcoxon_statistic": np.nan,
        "p_value": np.nan,
        "rank_biserial": np.nan,
        "effect_category": "undefined",
        "status": "insufficient_pairs",
    }

    if n_pairs == 0:
        return result

    result.update({
        "baseline_median": float(np.median(x)),
        "processed_median": float(np.median(y)),
        "median_difference": float(
            np.median(differences)
        ),
        "median_absolute_difference": float(
            np.median(np.abs(differences))
        ),
        "difference_q25": float(
            np.percentile(differences, 25)
        ),
        "difference_q75": float(
            np.percentile(differences, 75)
        ),
    })

    if n_pairs < MIN_PAIRS:
        return result

    effect = rank_biserial(differences)

    result["rank_biserial"] = effect
    result["effect_category"] = effect_category(effect)

    if not run_test:
        result["status"] = "descriptive_only"
        return result

    if np.all(differences == 0):
        result.update({
            "wilcoxon_statistic": 0.0,
            "p_value": 1.0,
            "status": "identical_values",
        })

        return result

    if result["n_nonzero_pairs"] < MIN_PAIRS:
        result["status"] = "insufficient_nonzero_pairs"
        return result

    statistic, p_value = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )

    result.update({
        "wilcoxon_statistic": float(statistic),
        "p_value": float(p_value),
        "status": "ok",
    })

    return result


def compare_methods(
    df,
    feature_columns,
    feature_to_group,
    speaker_id=None
):
    if speaker_id is None:
        subset = df
        scope = "all"
        run_test = False

    else:
        subset = df[
            df["speaker_id"] == speaker_id
        ]

        scope = str(speaker_id)
        run_test = True

    baseline = (
        subset[subset["method"] == BASELINE]
        .set_index("recording_id")
        .sort_index()
    )

    rows = []

    for method in METHODS:

        processed = (
            subset[subset["method"] == method]
            .set_index("recording_id")
            .sort_index()
        )

        if not baseline.index.equals(processed.index):
            raise ValueError(
                f"Recording mismatch: {scope}, {method}"
            )

        for feature in feature_columns:

            result = compare_feature(
                baseline,
                processed,
                feature,
                run_test=run_test,
            )

            rows.append({
                "speaker_id": scope,
                "method": method,
                "feature": feature,
                "feature_group": feature_to_group[feature],
                **result,
            })

    results = pd.DataFrame(rows)

    results["p_fdr"] = np.nan

    results["significant"] = pd.Series(
        pd.NA,
        index=results.index,
        dtype="boolean"
    )

    if run_test:
        # One FDR family per speaker:
        # both methods and all features.
        results["p_fdr"] = benjamini_hochberg(
            results["p_value"].to_numpy()
        )

        valid = results["p_fdr"].notna()

        results.loc[valid, "significant"] = (
            results.loc[valid, "p_fdr"] < ALPHA
        )

    return results


def create_summary(results, group_columns):
    summary = (
        results.groupby(group_columns)
        .agg(
            features=("feature", "count"),
            tested_features=("p_value", "count"),
            significant_features=(
                "significant",
                lambda x: int(x.fillna(False).sum())
            ),
            median_abs_effect=(
                "rank_biserial",
                lambda x: x.abs().median()
            ),
            large_effects=(
                "effect_category",
                lambda x: int((x == "large").sum())
            ),
            median_valid_pairs=("n_pairs", "median"),
        )
        .reset_index()
    )

    return summary


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(
        INPUT_DIR / "features_all.csv"
    )

    with open(
        INPUT_DIR / "feature_columns.json",
        encoding="utf-8"
    ) as file:
        feature_columns = json.load(file)

    with open(
        INPUT_DIR / "feature_groups.json",
        encoding="utf-8"
    ) as file:
        feature_groups = json.load(file)

    feature_to_group = {
        feature: group
        for group, features in feature_groups.items()
        for feature in features
    }

    if df.duplicated(
        ["recording_id", "method"]
    ).any():
        raise ValueError(
            "Duplicate recording-method pairs"
        )

    speakers = sorted(
        df["speaker_id"].unique()
    )

    # Pooled descriptive analysis.
    overall_results = compare_methods(
        df,
        feature_columns,
        feature_to_group,
    )

    overall_results.to_csv(
        OUTPUT_DIR / "overall_descriptive.csv",
        index=False
    )

    # Separate analysis for each speaker.
    speaker_results = []

    for speaker in speakers:

        result = compare_methods(
            df,
            feature_columns,
            feature_to_group,
            speaker_id=speaker,
        )

        speaker_results.append(result)

    speaker_results = pd.concat(
        speaker_results,
        ignore_index=True
    )

    speaker_results.to_csv(
        OUTPUT_DIR / "speaker_statistics.csv",
        index=False
    )

    method_summary = create_summary(
        speaker_results,
        ["speaker_id", "method"]
    )

    method_summary.to_csv(
        OUTPUT_DIR / "method_summary.csv",
        index=False
    )

    group_summary = create_summary(
        speaker_results,
        ["speaker_id", "method", "feature_group"]
    )

    group_summary.to_csv(
        OUTPUT_DIR / "feature_group_summary.csv",
        index=False
    )

    # Equal weight for each speaker.
    speaker_balanced = (
        speaker_results
        .groupby(["method", "feature", "feature_group"])
        .agg(
            speakers_with_effect=(
                "rank_biserial", "count"
            ),
            median_abs_effect=(
                "rank_biserial",
                lambda x: x.abs().median()
            ),
            median_signed_effect=(
                "rank_biserial", "median"
            ),
            median_paired_difference=(
                "median_difference", "median"
            ),
        )
        .reset_index()
    )

    speaker_balanced.to_csv(
        OUTPUT_DIR / "speaker_balanced_summary.csv",
        index=False
    )

    balanced_method_summary = (
        speaker_balanced[
            speaker_balanced["speakers_with_effect"]
            == len(speakers)
        ]
        .groupby("method")
        .agg(
            comparable_features=("feature", "count"),
            median_abs_effect=(
                "median_abs_effect", "median"
            ),
        )
    )

    print("\n========== STATISTICAL ANALYSIS ==========")

    print(f"Dataset shape: {df.shape}")
    print(f"Features: {len(feature_columns)}")
    print(f"Speakers: {len(speakers)}")
    print(f"Alpha: {ALPHA}")

    print("\n========== ANALYSIS STRUCTURE ==========")

    print(
        f"Overall comparisons: {len(overall_results)}"
    )

    print(
        f"Speaker comparisons: {len(speaker_results)}"
    )

    print(
        "Valid statistical tests:",
        speaker_results["p_value"].notna().sum()
    )

    print("\n========== SPEAKER RESULTS ==========")

    print(method_summary.to_string(index=False))

    print("\n========== SPEAKER-BALANCED RESULTS ==========")

    print(balanced_method_summary.to_string())

    print("\n========== COMPARISON STATUS ==========")

    print(
        speaker_results["status"]
        .value_counts()
        .to_string()
    )

    print("\n========== ANALYSIS COMPLETED ==========")

    print(f"Reports: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
