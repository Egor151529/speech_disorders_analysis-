import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import noisereduce as nr
import numpy as np
import pandas as pd
import soundfile as sf

from tqdm import tqdm

from config import (
    TORGO_DIR,
    PROCESSED_DIR,
    PREPROCESSING_FILE,
    PRIMARY_MICROPHONE,
    SAMPLE_RATE,
    TARGET_LUFS,
    TARGET_TRUE_PEAK,
    REMOVE_DC_OFFSET,
    NOISE_REDUCTION_ENABLED,
    NOISE_REDUCTION_STRENGTH,
    LOUDNESS_NORMALIZATION_ENABLED,
    MIN_LOUDNESS_DURATION,
    TRUE_PEAK_MARGIN,
    MAX_GAIN_DB,
)


def load_audio(audio_path):
    """Загрузка и приведение аудио к единому формату."""

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float64"
    )

    if audio.size == 0:
        raise ValueError("Empty audio signal")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples")

    # Преобразование в моно
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Изменение частоты дискретизации
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE
        )

    return audio, SAMPLE_RATE


def remove_dc_offset(audio):
    """Удаление постоянной составляющей."""

    return audio - np.mean(audio)


def reduce_noise(audio, sample_rate):
    """Щадящее спектральное шумоподавление."""

    if len(audio) < 1024:
        return audio

    return nr.reduce_noise(
        y=audio,
        sr=sample_rate,
        stationary=False,
        prop_decrease=NOISE_REDUCTION_STRENGTH,
        n_fft=512,
        hop_length=128
    )


def prevent_clipping(audio):
    """Предотвращение насыщения сигнала."""

    peak = np.max(np.abs(audio))

    if peak > 0.999:
        audio = audio * (0.999 / peak)

    return audio


def parse_loudness(value):
    """Обработка неопределённых значений громкости."""

    try:
        value = float(value)

        return value if np.isfinite(value) else np.nan

    except (TypeError, ValueError):
        return np.nan


def measure_audio_loudness(audio_path):
    """Измерение интегральной громкости и True Peak."""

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

    return {
        "lufs": parse_loudness(
            report.get("input_i")
        ),
        "true_peak": parse_loudness(
            report.get("input_tp")
        ),
    }


def apply_linear_gain(audio, gain_db):
    """Применение постоянного коэффициента усиления."""

    gain = 10 ** (gain_db / 20)

    return audio * gain


def normalize_loudness(input_path, output_path):
    """Линейная нормализация с контролем True Peak."""

    audio, sample_rate = sf.read(
        input_path,
        dtype="float64"
    )

    # Измерение исходных параметров
    input_metrics = measure_audio_loudness(
        input_path
    )

    input_lufs = input_metrics["lufs"]
    input_tp = input_metrics["true_peak"]

    peak_limit = (
        TARGET_TRUE_PEAK - TRUE_PEAK_MARGIN
    )

    # Усиление для достижения целевой громкости
    if np.isfinite(input_lufs):
        target_gain = TARGET_LUFS - input_lufs
    else:
        target_gain = 0.0

    # Ограничение усиления по True Peak
    if np.isfinite(input_tp):
        peak_gain = peak_limit - input_tp
    else:
        peak_gain = 0.0

    # Дополнительное ограничение по амплитуде
    sample_peak = np.max(np.abs(audio))

    if sample_peak > 0:
        sample_peak_gain = 20 * np.log10(
            0.999 / sample_peak
        )
    else:
        sample_peak_gain = 0.0

    # Выбор безопасного коэффициента усиления
    gain_db = min(
        target_gain,
        peak_gain,
        MAX_GAIN_DB,
        sample_peak_gain
    )

    peak_limited = (
        min(peak_gain, sample_peak_gain)
        < min(target_gain, MAX_GAIN_DB)
    )

    max_gain_limited = (
        MAX_GAIN_DB
        < min(target_gain, peak_gain, sample_peak_gain)
    )

    # Применение линейного усиления
    normalized = apply_linear_gain(
        audio,
        gain_db
    )

    # Сохранение WAV-файла
    sf.write(
        output_path,
        normalized,
        sample_rate,
        subtype="PCM_16"
    )

    # Независимая проверка сохранённого файла
    output_metrics = measure_audio_loudness(
        output_path
    )

    # Дополнительная коррекция True Peak
    for _ in range(3):

        output_tp = output_metrics["true_peak"]

        if not np.isfinite(output_tp):
            break

        if output_tp <= TARGET_TRUE_PEAK:
            break

        correction = peak_limit - output_tp

        gain_db += correction

        peak_limited = True

        normalized = apply_linear_gain(
            audio,
            gain_db
        )

        sf.write(
            output_path,
            normalized,
            sample_rate,
            subtype="PCM_16"
        )

        output_metrics = measure_audio_loudness(
            output_path
        )

    return {
        "input_i": input_lufs,
        "input_tp": input_tp,
        "output_i": output_metrics["lufs"],
        "output_tp": output_metrics["true_peak"],
        "gain_db": gain_db,
        "peak_limited": peak_limited,
        "max_gain_limited": max_gain_limited,
    }


def preprocess_audio(audio_path):
    """Полный цикл предобработки одной записи."""

    audio_path = Path(audio_path)

    relative_path = audio_path.relative_to(
        TORGO_DIR
    )

    output_path = PROCESSED_DIR / relative_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Загрузка аудио
    audio, sample_rate = load_audio(audio_path)

    original_duration = len(audio) / sample_rate

    # Этап 1. Удаление DC offset
    if REMOVE_DC_OFFSET:

        audio = remove_dc_offset(audio)

    # Этап 2. Спектральное шумоподавление
    noise_applied = False

    if (
        NOISE_REDUCTION_ENABLED
        and len(audio) >= 1024
    ):

        audio = reduce_noise(
            audio,
            sample_rate
        )

        noise_applied = True

    # Проверка корректности сигнала
    if not np.isfinite(audio).all():

        raise ValueError(
            "Invalid processed signal"
        )

    # Предотвращение клиппинга
    audio = prevent_clipping(audio)

    # Этап 3. Нормализация громкости
    loudness_info = {}

    loudness_applied = False

    loudness_status = "disabled"

    normalization_method = "none"

    if LOUDNESS_NORMALIZATION_ENABLED:

        loudness_status = "skipped_short"

        if original_duration >= MIN_LOUDNESS_DURATION:

            with tempfile.TemporaryDirectory() as tmp:

                temp_path = Path(tmp) / "temp.wav"

                sf.write(
                    temp_path,
                    audio,
                    sample_rate,
                    subtype="FLOAT"
                )

                loudness_info = normalize_loudness(
                    temp_path,
                    output_path
                )

                normalization_method = "linear_gain"

                input_lufs = parse_loudness(
                    loudness_info.get("input_i")
                )

                output_lufs = parse_loudness(
                    loudness_info.get("output_i")
                )

                loudness_applied = (
                    np.isfinite(input_lufs)
                    and np.isfinite(output_lufs)
                )

                loudness_status = (
                    "applied"
                    if loudness_applied
                    else "undefined_loudness"
                )

    # Сохранение без нормализации, если она
    # отключена или запись слишком короткая
    if normalization_method == "none":

        sf.write(
            output_path,
            audio,
            sample_rate,
            subtype="PCM_16"
        )

    # Проверка True Peak коротких записей
    # и записей без нормализации громкости
    if normalization_method == "none":

        metrics = measure_audio_loudness(
            output_path
        )

        loudness_info = {
            "input_i": metrics["lufs"],
            "input_tp": metrics["true_peak"],
            "output_i": metrics["lufs"],
            "output_tp": metrics["true_peak"],
            "gain_db": 0.0,
            "peak_limited": False,
            "max_gain_limited": False,
        }

        output_tp = metrics["true_peak"]

        if (
            np.isfinite(output_tp)
            and output_tp > TARGET_TRUE_PEAK
        ):

            peak_limit = (
                TARGET_TRUE_PEAK
                - TRUE_PEAK_MARGIN
            )

            correction = peak_limit - output_tp

            corrected_audio = apply_linear_gain(
                audio,
                correction
            )

            sf.write(
                output_path,
                corrected_audio,
                sample_rate,
                subtype="PCM_16"
            )

            metrics = measure_audio_loudness(
                output_path
            )

            loudness_info.update({
                "output_i": metrics["lufs"],
                "output_tp": metrics["true_peak"],
                "gain_db": correction,
                "peak_limited": True,
            })

            normalization_method = "peak_protection"

    # Получение информации о готовом файле
    info = sf.info(str(output_path))

    output_true_peak = parse_loudness(
        loudness_info.get("output_tp")
    )

    true_peak_exceeded = (
        output_true_peak > TARGET_TRUE_PEAK
        if np.isfinite(output_true_peak)
        else np.nan
    )

    return {
        "processed_path": str(output_path),

        "processed_duration": info.duration,

        "processed_sample_rate": info.samplerate,

        "processed_channels": info.channels,

        "processed_subtype": info.subtype,

        "dc_removal_applied": REMOVE_DC_OFFSET,

        "noise_reduction_applied": noise_applied,

        "loudness_applied": loudness_applied,

        "loudness_status": loudness_status,

        "normalization_method": normalization_method,

        "input_lufs": parse_loudness(
            loudness_info.get("input_i")
        ),

        "output_lufs": parse_loudness(
            loudness_info.get("output_i")
        ),

        "input_true_peak": parse_loudness(
            loudness_info.get("input_tp")
        ),

        "output_true_peak": output_true_peak,

        "gain_db": loudness_info.get(
            "gain_db", 0.0
        ),

        "peak_limited": loudness_info.get(
            "peak_limited", False
        ),

        "max_gain_limited": loudness_info.get(
            "max_gain_limited", False
        ),

        "true_peak_exceeded": true_peak_exceeded,

        "preprocessing_error": None,
    }


def preprocess_dataset(df):
    """Предобработка записей основного микрофона."""

    # Проверка доступности FFmpeg
    if shutil.which("ffmpeg") is None:

        raise RuntimeError(
            "FFmpeg not found in PATH"
        )

    # Выбор записей основного микрофона
    selected = df[
        (df["microphone"] == PRIMARY_MICROPHONE)
        & df["analysis_error"].isna()
    ].copy()

    records = []

    for row in tqdm(
        selected.to_dict("records"),
        desc="Preprocessing audio"
    ):

        try:

            result = preprocess_audio(
                row["audio_path"]
            )

            records.append({
                **row,
                **result
            })

        except Exception as error:

            records.append({
                **row,
                "preprocessing_error": str(error)
            })

            print(
                f"\nError: {row['audio_path']}: "
                f"{error}"
            )

    return pd.DataFrame(
        records,
        columns=None if records else [
            *selected.columns,
            "preprocessing_error"
        ]
    )


def save_preprocessing_report(df):
    """Сохранение отчёта о предобработке."""

    PREPROCESSING_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        PREPROCESSING_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nPreprocessing report saved: "
        f"{PREPROCESSING_FILE}"
    )


def print_preprocessing_statistics(df):
    """Вывод статистики предобработки."""

    print("\n========== PREPROCESSING ==========")

    print(f"Total selected files: {len(df)}")

    if df.empty:

        print("No files selected.")

        return

    valid = df[
        df["preprocessing_error"].isna()
    ]

    print(
        f"Successfully processed: {len(valid)}"
    )

    print(
        f"Failed files: {len(df) - len(valid)}"
    )

    if valid.empty:

        return

    print("\nLoudness normalization status:")

    print(
        valid["loudness_status"].value_counts()
    )

    print("\nNormalization methods:")

    print(
        valid["normalization_method"].value_counts()
    )

    print("\nInput loudness (LUFS):")

    print(
        valid["input_lufs"].describe()
    )

    print("\nOutput loudness (LUFS):")

    print(
        valid["output_lufs"].describe()
    )

    print("\nOutput true peak (dBTP):")

    print(
        valid["output_true_peak"].describe()
    )

    print("\nApplied gain (dB):")

    print(
        valid["gain_db"].describe()
    )

    print("\nPeak limited files:")

    print(
        valid["peak_limited"].sum()
    )

    print("\nMaximum gain limited files:")

    print(
        valid["max_gain_limited"].sum()
    )

    print("\nTrue peak violations:")

    print(
        valid["true_peak_exceeded"].sum()
    )

    print("\nUndefined true peak:")

    print(
        valid["output_true_peak"].isna().sum()
    )

    print("\nProcessed sample rates:")

    print(
        valid["processed_sample_rate"].value_counts()
    )

    print("\nProcessed channels:")

    print(
        valid["processed_channels"].value_counts()
    )

    print("\nProcessed audio subtypes:")

    print(
        valid["processed_subtype"].value_counts()
    )


def main():
    """Отдельный запуск модуля предобработки."""

    quality_file = (
        PREPROCESSING_FILE.parent
        / "audio_quality.csv"
    )

    if not quality_file.exists():

        raise FileNotFoundError(
            f"Quality report not found: {quality_file}"
        )

    quality_df = pd.read_csv(
        quality_file
    )

    processed_df = preprocess_dataset(
        quality_df
    )

    save_preprocessing_report(
        processed_df
    )

    print_preprocessing_statistics(
        processed_df
    )


if __name__ == "__main__":
    main()