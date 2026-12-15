import numpy as np
import pandas as pd
import soundfile as sf

from tqdm import tqdm

from config import METADATA_DIR


QUALITY_FILE = METADATA_DIR / "audio_quality.csv"


def amplitude_to_db(value):
    """Преобразование амплитуды в dBFS."""
    return float(20 * np.log10(max(value, 1e-12)))


def analyze_audio(audio_path):
    """Анализ технического качества аудиосигнала."""

    audio, sample_rate = sf.read(
        audio_path,
        dtype="float64"
    )

    if audio.size == 0:
        raise ValueError("Empty audio signal")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples")

    # Максимальная абсолютная амплитуда
    peak = np.max(np.abs(audio))

    # Среднеквадратичная амплитуда
    rms = np.sqrt(np.mean(audio ** 2))

    # Постоянная составляющая
    dc_offset = np.mean(audio)

    # Доля отсчётов около предельной амплитуды
    clipping_ratio = np.mean(
        np.abs(audio) >= 0.999
    )

    # Доля отсчётов с низкой амплитудой
    low_amplitude_ratio = np.mean(
        np.abs(audio) < 0.001
    )

    duration = len(audio) / sample_rate

    return {
        "peak_amplitude": float(peak),
        "peak_dbfs": amplitude_to_db(peak),
        "rms": float(rms),
        "rms_dbfs": amplitude_to_db(rms),
        "dc_offset": float(dc_offset),
        "clipping_ratio": float(clipping_ratio),
        "low_amplitude_ratio": float(
            low_amplitude_ratio
        ),
        "is_silent": bool(peak < 1e-6),
        "has_clipping": bool(clipping_ratio > 0),
        "is_short": bool(duration < 0.3),
        "is_long": bool(duration > 30),
    }


def analyze_dataset_quality(df):
    """Анализ качества всех записей датасета."""

    records = []

    for row in tqdm(
        df.to_dict("records"),
        desc="Analyzing audio quality"
    ):
        try:
            quality = analyze_audio(
                row["audio_path"]
            )

            records.append({
                **row,
                **quality,
                "analysis_error": None,
            })

        except Exception as error:
            records.append({
                **row,
                "analysis_error": str(error),
            })

            print(
                f"Error: {row['audio_path']}: "
                f"{error}"
            )

    return pd.DataFrame(records)


def save_quality_report(df):
    """Сохранение результатов анализа."""

    QUALITY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        QUALITY_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nQuality report saved: {QUALITY_FILE}")


def print_quality_statistics(df):
    """Вывод статистики качества аудио."""

    print("\n========== AUDIO QUALITY ==========")

    print(f"Total files: {len(df)}")

    valid = df[df["analysis_error"].isna()]

    print(f"Successfully analyzed: {len(valid)}")
    print(f"Failed files: {len(df) - len(valid)}")

    if valid.empty:
        return

    print(f"Silent files: {valid['is_silent'].sum()}")
    print(f"Clipping flags: {valid['has_clipping'].sum()}")
    print(f"Short files: {valid['is_short'].sum()}")
    print(f"Long files: {valid['is_long'].sum()}")

    print("\nPeak level (dBFS):")
    print(valid["peak_dbfs"].describe())

    print("\nRMS level (dBFS):")
    print(valid["rms_dbfs"].describe())

    print("\nDC offset:")
    print(valid["dc_offset"].describe())

    print("\nClipping ratio:")
    print(valid["clipping_ratio"].describe())

    print("\nQuality by microphone:")

    print(
        valid.groupby("microphone")[
            ["peak_dbfs", "rms_dbfs", "clipping_ratio"]
        ].mean()
    )