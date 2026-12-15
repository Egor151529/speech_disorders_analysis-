import json
import subprocess

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt

from tqdm import tqdm

from config import (
    PREPROCESSING_FILE,
    COMPARISON_FILE,
    PREPROCESSING_PLOTS_DIR,
    TARGET_LUFS,
    TARGET_TRUE_PEAK,
    LOUDNESS_TOLERANCE,
    VISUALIZATION_SAMPLES,
    RANDOM_STATE,
)

from src.audio_quality import analyze_audio


def measure_loudness(audio_path):
    """Независимое измерение громкости аудиофайла."""

    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-i", str(audio_path),
        "-af", "loudnorm=print_format=json",
        "-f", "null",
        "-"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr)

    start = result.stderr.rfind("{")
    end = result.stderr.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Loudness report not found")

    report = json.loads(
        result.stderr[start:end + 1]
    )

    loudness = float(report["input_i"])
    true_peak = float(report["input_tp"])

    return {
        "lufs": (
            loudness
            if np.isfinite(loudness)
            else np.nan
        ),
        "true_peak": (
            true_peak
            if np.isfinite(true_peak)
            else np.nan
        ),
    }


def compare_audio(row):
    """Сравнение исходной и обработанной записи."""

    raw_path = row["audio_path"]
    processed_path = row["processed_path"]

    raw_quality = analyze_audio(raw_path)
    processed_quality = analyze_audio(processed_path)

    raw_loudness = measure_loudness(raw_path)
    processed_loudness = measure_loudness(
        processed_path
    )

    raw_info = sf.info(raw_path)
    processed_info = sf.info(processed_path)

    result = {}

    for key, value in raw_quality.items():
        result[f"raw_{key}"] = value

    for key, value in processed_quality.items():
        result[f"processed_{key}"] = value

    raw_lufs = raw_loudness["lufs"]
    processed_lufs = processed_loudness["lufs"]

    loudness_error = abs(
        processed_lufs - TARGET_LUFS
    )

    result.update({
        "raw_lufs": raw_lufs,
        "processed_lufs": processed_lufs,
        "raw_true_peak": raw_loudness["true_peak"],
        "processed_true_peak": (
            processed_loudness["true_peak"]
        ),
        "loudness_change": (
            processed_lufs - raw_lufs
        ),
        "loudness_error": loudness_error,
        "within_loudness_target": (
            loudness_error <= LOUDNESS_TOLERANCE
            if np.isfinite(loudness_error)
            else np.nan
        ),
        "true_peak_exceeded": (
            processed_loudness["true_peak"]
            > TARGET_TRUE_PEAK
        ),
        "duration_difference": (
            processed_info.duration
            - raw_info.duration
        ),
        "duration_preserved": (
            abs(
                processed_info.duration
                - raw_info.duration
            ) <= 1 / processed_info.samplerate
        ),
        "new_clipping": (
            processed_quality["has_clipping"]
            and not raw_quality["has_clipping"]
        ),
        "comparison_error": None,
    })

    return result


def compare_dataset():
    """Сравнение всех успешно обработанных файлов."""

    df = pd.read_csv(PREPROCESSING_FILE)

    df = df[
        df["preprocessing_error"].isna()
    ].copy()

    records = []

    for row in tqdm(
        df.to_dict("records"),
        desc="Comparing audio"
    ):
        try:
            comparison = compare_audio(row)

            records.append({
                **row,
                **comparison
            })

        except Exception as error:
            records.append({
                **row,
                "comparison_error": str(error)
            })

            print(f"\nError: {error}")

    result = pd.DataFrame(records)

    result.to_csv(
        COMPARISON_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nComparison saved: {COMPARISON_FILE}")

    return result


def print_comparison_statistics(df):
    """Вывод результатов сравнения."""

    print("\n========== AUDIO COMPARISON ==========")

    if df.empty:
        print("No files to compare.")
        return

    valid = df[df["comparison_error"].isna()]

    print(f"Compared files: {len(valid)}")
    print(f"Failed files: {len(df) - len(valid)}")

    if valid.empty:
        return

    measured = valid[
        valid["processed_lufs"].notna()
    ]

    print("\nLoudness target:")

    print(
        f"Within target: "
        f"{measured['within_loudness_target'].sum()}"
    )

    print(f"Measured files: {len(measured)}")

    if len(measured):
        percentage = (
            measured["within_loudness_target"].sum()
            / len(measured) * 100
        )

        print(f"Target compliance: {percentage:.2f}%")

    print(
        f"True peak violations: "
        f"{valid['true_peak_exceeded'].sum()}"
    )

    print(
        f"Duration changes: "
        f"{(~valid['duration_preserved'].astype(bool)).sum()}"
    )

    print(
        f"New clipping flags: "
        f"{valid['new_clipping'].sum()}"
    )

    print("\nMean quality metrics:")

    columns = [
        "raw_lufs",
        "processed_lufs",
        "raw_rms_dbfs",
        "processed_rms_dbfs",
        "raw_peak_dbfs",
        "processed_peak_dbfs",
        "raw_clipping_ratio",
        "processed_clipping_ratio",
    ]

    print(valid[columns].mean())

    print("\nMean absolute DC offset:")

    print(
        valid[
            ["raw_dc_offset", "processed_dc_offset"]
        ].abs().mean()
    )

    print("\nLoudness error:")
    print(measured["loudness_error"].describe())


def plot_audio_comparison(row):
    """Осциллограммы и спектрограммы двух сигналов."""

    raw, raw_sr = sf.read(row["audio_path"])

    processed, processed_sr = sf.read(
        row["processed_path"]
    )

    # Общий масштаб осциллограмм
    peak = max(
        np.max(np.abs(raw)),
        np.max(np.abs(processed)),
        1e-8
    )

    # Спектрограммы
    raw_stft = np.abs(
        librosa.stft(
            raw,
            n_fft=512,
            hop_length=128
        )
    )

    processed_stft = np.abs(
        librosa.stft(
            processed,
            n_fft=512,
            hop_length=128
        )
    )

    # Единая опорная амплитуда
    reference = max(
        raw_stft.max(),
        processed_stft.max(),
        1e-8
    )

    raw_db = librosa.amplitude_to_db(
        raw_stft,
        ref=reference,
        top_db=None
    )

    processed_db = librosa.amplitude_to_db(
        processed_stft,
        ref=reference,
        top_db=None
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 8)
    )

    raw_time = np.arange(len(raw)) / raw_sr

    processed_time = (
        np.arange(len(processed))
        / processed_sr
    )

    axes[0, 0].plot(
        raw_time,
        raw,
        linewidth=0.6
    )

    axes[0, 0].set_title("Original waveform")

    axes[0, 1].plot(
        processed_time,
        processed,
        linewidth=0.6
    )

    axes[0, 1].set_title("Processed waveform")

    duration = max(
        len(raw) / raw_sr,
        len(processed) / processed_sr
    )

    for ax in axes[0]:
        ax.set_ylim(-peak * 1.05, peak * 1.05)
        ax.set_xlim(0, duration)
        ax.set_xlabel("Time, s")
        ax.set_ylabel("Amplitude")
        ax.grid(alpha=0.3)

    image = librosa.display.specshow(
        raw_db,
        sr=raw_sr,
        hop_length=128,
        x_axis="time",
        y_axis="linear",
        vmin=-80,
        vmax=0,
        ax=axes[1, 0]
    )

    axes[1, 0].set_title("Original spectrogram")

    librosa.display.specshow(
        processed_db,
        sr=processed_sr,
        hop_length=128,
        x_axis="time",
        y_axis="linear",
        vmin=-80,
        vmax=0,
        ax=axes[1, 1]
    )

    axes[1, 1].set_title(
        "Processed spectrogram"
    )

    for ax in axes[1]:
        ax.set_xlim(0, duration)
        ax.set_ylim(0, 8000)

    fig.colorbar(
        image,
        ax=axes[1, :],
        format="%+2.0f dB"
    )

    name = (
        f"{row['speaker_id']}_"
        f"{row['session']}_"
        f"{row['file_id']}"
    )

    fig.suptitle(name)

    fig.subplots_adjust(
        hspace=0.35,
        wspace=0.3,
        right=0.88
    )

    output_path = (
        PREPROCESSING_PLOTS_DIR
        / f"{name}_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_loudness_distribution(df):
    """Распределение громкости до и после обработки."""

    fig, ax = plt.subplots(figsize=(10, 6))

    bins = np.arange(-80, 2, 2)

    ax.hist(
        df["raw_lufs"].dropna(),
        bins=bins,
        alpha=0.6,
        label="Original"
    )

    ax.hist(
        df["processed_lufs"].dropna(),
        bins=bins,
        alpha=0.6,
        label="Processed"
    )

    ax.axvline(
        TARGET_LUFS,
        linestyle="--",
        label="Target loudness"
    )

    ax.set_xlabel("Loudness, LUFS")
    ax.set_ylabel("Number of recordings")
    ax.set_title("Loudness before and after preprocessing")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        PREPROCESSING_PLOTS_DIR
        / "loudness_distribution.png",
        dpi=200
    )

    plt.close(fig)


def generate_plots(df):
    """Создание итоговых визуализаций."""

    if df.empty:
        return

    valid = df[df["comparison_error"].isna()]

    if valid.empty:
        return

    plot_loudness_distribution(valid)

    candidates = valid[
        (valid["duration"] >= 1)
        & (valid["duration"] <= 10)
    ]

    if not candidates.empty:
        samples = candidates.sample(
            n=min(
                VISUALIZATION_SAMPLES,
                len(candidates)
            ),
            random_state=RANDOM_STATE
        )

        for row in samples.to_dict("records"):
            plot_audio_comparison(row)

    print(
        f"\nPlots saved: "
        f"{PREPROCESSING_PLOTS_DIR}"
    )


def main():
    df = compare_dataset()

    print_comparison_statistics(df)

    generate_plots(df)


if __name__ == "__main__":
    main()