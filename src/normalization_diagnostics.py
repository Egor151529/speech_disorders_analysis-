import pandas as pd

from config import (
    COMPARISON_FILE,
    METADATA_DIR,
    TARGET_TRUE_PEAK,
    LOUDNESS_TOLERANCE,
)


def main():

    df = pd.read_csv(COMPARISON_FILE)

    df = df[df["comparison_error"].isna()].copy()

    print("\n========== NORMALIZATION DIAGNOSTICS ==========")

    # Превышения True Peak
    peak_violations = df[
        df["processed_true_peak"] > TARGET_TRUE_PEAK
    ].copy()

    peak_violations["peak_excess"] = (
        peak_violations["processed_true_peak"]
        - TARGET_TRUE_PEAK
    )

    print("\nTrue peak violations:")
    print(len(peak_violations))

    print("\nMaximum measured true peak:")
    print(df["processed_true_peak"].max())

    print("\nTrue peak excess statistics:")
    print(peak_violations["peak_excess"].describe())

    print("\nViolations greater than 0.1 dB:")
    print((peak_violations["peak_excess"] > 0.1).sum())

    print("\nViolations greater than 0.5 dB:")
    print((peak_violations["peak_excess"] > 0.5).sum())

    # Отклонения громкости
    loudness_violations = df[
        df["loudness_error"] > LOUDNESS_TOLERANCE
    ].copy()

    print("\nLoudness violations:")
    print(len(loudness_violations))

    print("\nDuration of problematic recordings:")
    print(loudness_violations["duration"].describe())

    print("\nViolations by speaker:")
    print(
        loudness_violations["speaker_id"].value_counts()
    )

    # Доля отклонений в зависимости от длительности
    measured = df[df["processed_lufs"].notna()].copy()

    measured["duration_group"] = pd.cut(
        measured["duration"],
        bins=[0, 1, 2, 3, 5, 10, float("inf")],
        labels=[
            "0-1 s",
            "1-2 s",
            "2-3 s",
            "3-5 s",
            "5-10 s",
            "10+ s",
        ],
        include_lowest=True
    )

    print("\nLoudness error by duration:")

    print(
        measured.groupby(
            "duration_group",
            observed=True
        )["loudness_error"].agg(
            ["count", "mean", "median", "max"]
        )
    )

    # Сохранение проблемных записей
    peak_violations.sort_values(
        "peak_excess",
        ascending=False
    ).to_csv(
        METADATA_DIR / "true_peak_violations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    loudness_violations.sort_values(
        "loudness_error",
        ascending=False
    ).to_csv(
        METADATA_DIR / "loudness_violations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDiagnostic reports saved.")


if __name__ == "__main__":
    main()