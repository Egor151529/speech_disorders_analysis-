import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import parselmouth

from pathlib import Path
from tqdm import tqdm

from config import (
    TORGO_DIR,
    PREPROCESSING_FILE,
    PRIMARY_MICROPHONE,
    SAMPLE_RATE,
)

from src.preprocessing import (
    load_audio,
    remove_dc_offset,
    reduce_noise,
)

from src.spectral_subtraction import (
    spectral_subtraction,
)


# ==============================
# Пути и параметры эксперимента
# ==============================

PROJECT_DIR = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = (
    PROJECT_DIR
    / "data"
    / "experiments"
    / "noise_reduction"
)

REPORT_FILE = (
    PROJECT_DIR
    / "data"
    / "metadata"
    / "noise_reduction_comparison.csv"
)

PLOTS_DIR = (
    PROJECT_DIR
    / "results"
    / "plots"
    / "noise_reduction"
)

SUMMARY_FILE = (
    EXPERIMENT_DIR
    / "noise_reduction_summary.csv"
)

METHODS = [
    "baseline",
    "spectral_gating",
    "spectral_subtraction",
]

FRAME_LENGTH = 512

HOP_LENGTH = 128

EPS = 1e-12

# None — обработка всех записей.
# Для пробного запуска можно поставить 30.
MAX_FILES = None

# Количество примеров для визуализации
PLOT_EXAMPLES = 5


# ==============================
# Подготовка папок
# ==============================

def create_directories():

    for method in METHODS:

        (EXPERIMENT_DIR / method).mkdir(
            parents=True,
            exist_ok=True
        )

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ==============================
# Основные акустические метрики
# ==============================

def power_to_db(power):

    return 10 * np.log10(
        max(float(power), EPS)
    )


def calculate_rms_dbfs(audio):

    return power_to_db(
        np.mean(audio ** 2)
    )


def calculate_peak_dbfs(audio):

    peak = np.max(np.abs(audio))

    return 20 * np.log10(
        max(float(peak), EPS)
    )


def calculate_frame_power(audio):

    if len(audio) < FRAME_LENGTH:

        audio = np.pad(
            audio,
            (0, FRAME_LENGTH - len(audio))
        )

    frames = librosa.util.frame(
        audio,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )

    return np.mean(
        frames ** 2,
        axis=0
    )


# ==============================
# Маски тихих и активных кадров
# ==============================

def create_reference_masks(audio):

    frame_power = calculate_frame_power(audio)

    noise_threshold = np.percentile(
        frame_power,
        15
    )

    speech_threshold = np.percentile(
        frame_power,
        70
    )

    noise_mask = frame_power <= noise_threshold

    speech_mask = frame_power >= speech_threshold

    # Если маски пересекаются или кадров
    # слишком мало, оценка ненадёжна.
    if (
        len(frame_power) < 10
        or np.any(noise_mask & speech_mask)
    ):

        noise_mask[:] = False
        speech_mask[:] = False

    return noise_mask, speech_mask


# ==============================
# Оценка отношения сигнал/шум
# ==============================

def calculate_noise_metrics(
    audio,
    noise_mask,
    speech_mask
):

    frame_power = calculate_frame_power(audio)

    if (
        not np.any(noise_mask)
        or not np.any(speech_mask)
    ):

        return {
            "noise_power_db": np.nan,
            "speech_power_db": np.nan,
            "estimated_snr_db": np.nan,
        }

    noise_power = np.mean(
        frame_power[noise_mask]
    )

    active_power = np.mean(
        frame_power[speech_mask]
    )

    # Приближённая оценка мощности речи
    speech_power = active_power - noise_power

    if speech_power <= EPS:

        estimated_snr = np.nan

    else:

        estimated_snr = 10 * np.log10(
            speech_power / max(noise_power, EPS)
        )

    return {
        "noise_power_db": power_to_db(
            noise_power
        ),

        "speech_power_db": power_to_db(
            active_power
        ),

        "estimated_snr_db": estimated_snr,
    }


# ==============================
# Анализ основного тона
# ==============================

def calculate_pitch_metrics(
    audio,
    sample_rate
):

    result = {
        "f0_mean": np.nan,
        "f0_std": np.nan,
        "voiced_ratio": np.nan,
    }

    if len(audio) / sample_rate < 0.1:

        return result

    try:

        sound = parselmouth.Sound(
            audio,
            sampling_frequency=sample_rate
        )

        pitch = sound.to_pitch(
            time_step=0.01,
            pitch_floor=75,
            pitch_ceiling=600
        )

        frequencies = (
            pitch.selected_array["frequency"]
        )

        voiced = frequencies[
            frequencies > 0
        ]

        if len(frequencies) > 0:

            result["voiced_ratio"] = (
                len(voiced) / len(frequencies)
            )

        if len(voiced) > 0:

            result["f0_mean"] = np.mean(
                voiced
            )

            result["f0_std"] = np.std(
                voiced
            )

    except Exception:

        pass

    return result


# ==============================
# Общая функция расчёта метрик
# ==============================

def calculate_metrics(
    audio,
    sample_rate,
    noise_mask,
    speech_mask
):

    return {
        "duration": len(audio) / sample_rate,

        "rms_dbfs": calculate_rms_dbfs(
            audio
        ),

        "peak_dbfs": calculate_peak_dbfs(
            audio
        ),

        **calculate_noise_metrics(
            audio,
            noise_mask,
            speech_mask
        ),

        **calculate_pitch_metrics(
            audio,
            sample_rate
        ),
    }


# ==============================
# Сохранение аудиозаписи
# ==============================

def save_audio(
    audio,
    sample_rate,
    relative_path,
    method
):

    output_path = (
        EXPERIMENT_DIR
        / method
        / relative_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # FLOAT используется для эксперимента,
    # чтобы не вносить дополнительное
    # квантование и ограничение амплитуды.
    sf.write(
        output_path,
        audio,
        sample_rate,
        subtype="FLOAT"
    )

    return output_path


# ==============================
# Обработка одной аудиозаписи
# ==============================

def process_record(row):

    audio_path = Path(
        row["audio_path"]
    ).resolve()

    relative_path = audio_path.relative_to(
        Path(TORGO_DIR).resolve()
    )

    audio, sample_rate = load_audio(
        audio_path
    )

    baseline = remove_dc_offset(audio)

    noise_mask, speech_mask = (
        create_reference_masks(baseline)
    )

    variants = {
        "baseline": baseline,

        "spectral_gating": reduce_noise(
            baseline.copy(),
            sample_rate
        ),

        "spectral_subtraction":
            spectral_subtraction(
                baseline.copy(),
                sample_rate=sample_rate
            ),
    }

    baseline_metrics = calculate_metrics(
        baseline,
        sample_rate,
        noise_mask,
        speech_mask
    )

    records = []

    for method, signal in variants.items():

        if not np.isfinite(signal).all():

            raise ValueError(
                f"Invalid signal: {method}"
            )

        if len(signal) != len(baseline):

            raise ValueError(
                f"Duration changed: {method}"
            )

        metrics = calculate_metrics(
            signal,
            sample_rate,
            noise_mask,
            speech_mask
        )

        output_path = save_audio(
            signal,
            sample_rate,
            relative_path,
            method
        )

        records.append({
            "speaker_id": row["speaker_id"],

            "audio_path": str(audio_path),

            "relative_path": str(relative_path),

            "microphone": row["microphone"],

            "method": method,

            "output_path": str(output_path),

            **metrics,

            "snr_improvement_db": (
                metrics["estimated_snr_db"]
                - baseline_metrics[
                    "estimated_snr_db"
                ]
            ),

            "noise_attenuation_db": (
                baseline_metrics["noise_power_db"]
                - metrics["noise_power_db"]
            ),

            "speech_attenuation_db": (
                baseline_metrics["speech_power_db"]
                - metrics["speech_power_db"]
            ),

            "f0_mean_change_hz": (
                metrics["f0_mean"]
                - baseline_metrics["f0_mean"]
            ),

            "f0_std_change_hz": (
                metrics["f0_std"]
                - baseline_metrics["f0_std"]
            ),

            "voiced_ratio_change": (
                metrics["voiced_ratio"]
                - baseline_metrics["voiced_ratio"]
            ),

            "duration_change": (
                metrics["duration"]
                - baseline_metrics["duration"]
            ),

            "experiment_error": None,
        })

    return records, variants, sample_rate


# ==============================
# Визуализация аудиозаписей
# ==============================

def plot_audio_comparison(
    variants,
    sample_rate,
    file_id
):

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15, 11),
        constrained_layout=True
    )

    titles = {
        "baseline": "Baseline",
        "spectral_gating": "Spectral gating",
        "spectral_subtraction":
            "Spectral subtraction",
    }

    # Общий масштаб амплитуды
    max_amplitude = max(
        np.max(np.abs(audio))
        for audio in variants.values()
    )

    max_amplitude = max(
        max_amplitude,
        EPS
    )

    spectrograms = {}

    for method, audio in variants.items():

        spectrum = np.abs(
            librosa.stft(
                audio,
                n_fft=512,
                hop_length=128
            )
        )

        spectrograms[method] = spectrum

    # Общий опорный уровень для спектрограмм
    reference = max(
        float(np.max(spectrum))
        for spectrum in spectrograms.values()
    )

    reference = max(reference, EPS)

    for i, method in enumerate(METHODS):

        audio = variants[method]

        time = np.arange(
            len(audio)
        ) / sample_rate

        axes[i, 0].plot(
            time,
            audio,
            linewidth=0.6
        )

        axes[i, 0].set_title(
            titles[method] + " waveform"
        )

        axes[i, 0].set_xlabel("Time, s")

        axes[i, 0].set_ylabel("Amplitude")

        axes[i, 0].set_ylim(
            -max_amplitude * 1.05,
            max_amplitude * 1.05
        )

        axes[i, 0].grid(
            alpha=0.2
        )

        spectrum_db = librosa.amplitude_to_db(
            spectrograms[method],
            ref=reference,
            top_db=None
        )

        image = axes[i, 1].imshow(
            spectrum_db,
            origin="lower",
            aspect="auto",
            extent=[
                0,
                len(audio) / sample_rate,
                0,
                sample_rate / 2
            ],
            cmap="magma",
            vmin=-80,
            vmax=0
        )

        axes[i, 1].set_title(
            titles[method] + " spectrogram"
        )

        axes[i, 1].set_xlabel("Time, s")

        axes[i, 1].set_ylabel("Frequency, Hz")

    fig.colorbar(
        image,
        ax=axes[:, 1],
        label="Magnitude, dB",
        shrink=0.85
    )

    fig.suptitle(
        file_id,
        fontsize=14
    )

    fig.savefig(
        PLOTS_DIR / f"{file_id}_comparison.png",
        dpi=160
    )

    plt.close(fig)


# ==============================
# Итоговые графики
# ==============================

def plot_summary(df):

    metrics = {
        "estimated_snr_db":
            "Estimated SNR, dB",

        "snr_improvement_db":
            "Estimated SNR improvement, dB",

        "noise_attenuation_db":
            "Noise attenuation, dB",

        "speech_attenuation_db":
            "Active-frame attenuation, dB",

        "f0_mean_change_hz":
            "Mean F0 change, Hz",

        "f0_std_change_hz":
            "F0 standard deviation change, Hz",

        "voiced_ratio_change":
            "Voiced frame ratio change",
    }

    for column, title in metrics.items():

        values = [
            df.loc[
                df["method"] == method,
                column
            ].dropna().to_numpy()

            for method in METHODS
        ]

        if not any(len(v) for v in values):

            continue

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        ax.boxplot(
            values,
            showfliers=True
        )

        ax.set_xticks(
            [1, 2, 3]
        )

        ax.set_xticklabels(
            [
                "Baseline",
                "Spectral gating",
                "Spectral subtraction",
            ]
        )

        ax.set_title(title)

        ax.set_ylabel(title)

        ax.grid(
            axis="y",
            alpha=0.3
        )

        fig.tight_layout()

        fig.savefig(
            PLOTS_DIR / f"{column}.png",
            dpi=160
        )

        plt.close(fig)


# ==============================
# Сводная статистика
# ==============================

def print_statistics(df):

    print(
        "\n========== NOISE REDUCTION =========="
    )

    print(
        f"Total experiment rows: {len(df)}"
    )

    valid = df[
        df["experiment_error"].isna()
    ].copy()

    print(
        f"Successful rows: {len(valid)}"
    )

    print(
        f"Failed source files: "
        f"{df['experiment_error'].notna().sum()}"
    )

    if valid.empty:

        return

    print("\nFiles by method:")

    print(
        valid["method"].value_counts()
    )

    columns = [
        "rms_dbfs",
        "peak_dbfs",
        "estimated_snr_db",
        "snr_improvement_db",
        "noise_attenuation_db",
        "speech_attenuation_db",
        "f0_mean_change_hz",
        "f0_std_change_hz",
        "voiced_ratio_change",
        "duration_change",
    ]

    summary = valid.groupby(
        "method"
    )[columns].agg(
        ["count", "mean", "median", "std"]
    )

    summary.to_csv(
        SUMMARY_FILE,
        encoding="utf-8-sig"
    )

    for column in columns:

        print(f"\n{column}:")

        print(
            valid.groupby("method")[column]
            .agg(["count", "mean", "median"])
            .round(4)
        )

    print("\nAbsolute F0 changes:")

    print(
        valid.assign(
            absolute_f0_change=(
                valid["f0_mean_change_hz"].abs()
            )
        ).groupby("method")[
            "absolute_f0_change"
        ].agg(["count", "mean", "median"])
    )

    print(
        "\nDuration changes:",
        (valid["duration_change"] != 0).sum()
    )

    plot_summary(valid)

    print(
        f"\nSummary saved: {SUMMARY_FILE}"
    )


# ==============================
# Запуск эксперимента
# ==============================

def main():

    create_directories()

    quality_file = (
        PREPROCESSING_FILE.parent
        / "audio_quality.csv"
    )

    if not quality_file.exists():

        raise FileNotFoundError(
            f"Quality report not found: "
            f"{quality_file}"
        )

    df = pd.read_csv(
        quality_file
    )

    selected = df[
        (df["microphone"] == PRIMARY_MICROPHONE)
        & df["analysis_error"].isna()
    ].copy()

    if MAX_FILES is not None:

        selected = selected.sample(
            n=min(MAX_FILES, len(selected)),
            random_state=42
        )

    print(
        f"Selected source files: {len(selected)}"
    )

    records = []

    plotted = 0

    for row in tqdm(
        selected.to_dict("records"),
        desc="Noise reduction experiment"
    ):

        try:

            result, variants, sample_rate = (
                process_record(row)
            )

            records.extend(result)

        except Exception as error:

            records.append({
                "speaker_id": row["speaker_id"],

                "audio_path": row["audio_path"],

                "experiment_error": str(error),
            })

            print(
                f"\nError: {row['audio_path']}: "
                f"{error}"
            )

            continue

        if (
            plotted < PLOT_EXAMPLES
            and len(variants["baseline"])
            >= sample_rate
        ):

            path = Path(
                row["audio_path"]
            )

            file_id = (
                f"{row['speaker_id']}_"
                f"{path.parent.parent.name}_"
                f"{path.stem}"
            )

            try:

                plot_audio_comparison(
                    variants,
                    sample_rate,
                    file_id
                )

                plotted += 1

            except Exception as error:

                print(
                    f"\nPlot error: {error}"
                )

    if not records:

        print("No files selected.")

        return

    result_df = pd.DataFrame(
        records
    )

    result_df.to_csv(
        REPORT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print_statistics(result_df)

    print(
        f"\nReport saved: {REPORT_FILE}"
    )

    print(
        f"Plots saved: {PLOTS_DIR}"
    )


if __name__ == "__main__":
    main()
