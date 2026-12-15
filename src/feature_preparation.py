
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "data" / "metadata" / "acoustic_features.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "metadata" / "prepared_features"
)

METHODS = [
    "baseline",
    "spectral_gating",
    "spectral_subtraction",
]

METADATA_COLUMNS = [
    "speaker_id",
    "session",
    "file_id",
    "relative_path",
    "method",
    "final_path",
    "microphone",
    "gender",
    "diagnosis",
]

SERVICE_COLUMNS = [
    "feature_warning",
    "feature_error",
]


def get_feature_groups(feature_columns):
    groups = {
        "temporal_energy": [],
        "temporal_webrtc": [],
        "voice": [],
        "formants": [],
        "energy": [],
        "spectral": [],
        "mfcc": [],
        "mfcc_delta": [],
        "mfcc_delta2": [],
    }

    for col in feature_columns:

        if col.startswith("energy_"):
            groups["temporal_energy"].append(col)

        elif col.startswith("webrtc_"):
            groups["temporal_webrtc"].append(col)

        elif col.startswith("mfcc_delta2_"):
            groups["mfcc_delta2"].append(col)

        elif col.startswith("mfcc_delta_"):
            groups["mfcc_delta"].append(col)

        elif col.startswith("mfcc_"):
            groups["mfcc"].append(col)

        elif "_formant_" in col:
            groups["formants"].append(col)

        elif col.startswith(("spectral_", "zcr_")):
            groups["spectral"].append(col)

        elif col.startswith(("rms_", "intensity_")):
            groups["energy"].append(col)

        elif col == "duration" or col.startswith(
            ("f0_", "praat_", "jitter_", "shimmer_", "hnr_")
        ):
            groups["voice"].append(col)

        else:
            raise ValueError(f"Unknown feature: {col}")

    return groups


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    if df["feature_error"].notna().any():
        raise ValueError("Feature extraction errors detected")

    excluded = METADATA_COLUMNS + SERVICE_COLUMNS

    feature_columns = [
        col for col in df.columns
        if col not in excluded
    ]

    if len(feature_columns) != 140:
        raise ValueError(
            f"Expected 140 features, got {len(feature_columns)}"
        )

    if df["relative_path"].isna().any():
        raise ValueError("Missing recording keys")

    if df.duplicated(["relative_path", "method"]).any():
        raise ValueError("Duplicate recording-method pairs")

    if set(df["method"].unique()) != set(METHODS):
        raise ValueError("Unexpected preprocessing methods")

    method_sets = df.groupby("relative_path")["method"].agg(set)

    if not method_sets.apply(
        lambda values: values == set(METHODS)
    ).all():
        raise ValueError("Incomplete recording triplets")

    prepared = df[METADATA_COLUMNS + feature_columns].copy()

    prepared.insert(
        0,
        "recording_id",
        prepared["relative_path"].astype(str)
    )

    for col in feature_columns:
        prepared[col] = pd.to_numeric(
            prepared[col],
            errors="raise"
        )

    if np.isinf(prepared[feature_columns].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values detected")

    feature_groups = get_feature_groups(feature_columns)

    prepared.to_csv(
        OUTPUT_DIR / "features_all.csv",
        index=False
    )

    summary = []

    for method in METHODS:
        subset = prepared[
            prepared["method"] == method
        ].copy()

        subset = subset.sort_values(
            "recording_id"
        ).reset_index(drop=True)

        subset.to_csv(
            OUTPUT_DIR / f"features_{method}.csv",
            index=False
        )

        summary.append({
            "method": method,
            "rows": len(subset),
            "unique_recordings": subset[
                "recording_id"
            ].nunique(),
            "speakers": subset["speaker_id"].nunique(),
            "feature_count": len(feature_columns),
            "missing_values": int(
                subset[feature_columns].isna().sum().sum()
            ),
        })

    with open(
        OUTPUT_DIR / "feature_columns.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(feature_columns, file, indent=4)

    with open(
        OUTPUT_DIR / "feature_groups.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(feature_groups, file, indent=4)

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        OUTPUT_DIR / "preparation_summary.csv",
        index=False
    )

    print("\n========== FEATURE PREPARATION ==========")

    print(f"Input shape: {df.shape}")
    print(f"Prepared shape: {prepared.shape}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Unique recordings: {prepared['recording_id'].nunique()}")
    print(f"Speakers: {prepared['speaker_id'].nunique()}")

    print("\n========== FEATURE GROUPS ==========")

    for name, columns in feature_groups.items():
        print(f"{name}: {len(columns)}")

    print("\n========== METHOD DATASETS ==========")
    print(summary_df.to_string(index=False))

    print("\n========== TARGET DISTRIBUTION ==========")

    print(
        prepared.groupby(
            ["speaker_id", "diagnosis"],
            dropna=False
        )["recording_id"].nunique().to_string()
    )

    print("\n========== PREPARATION COMPLETED ==========")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
