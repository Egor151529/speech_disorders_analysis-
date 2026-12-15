import re

import pandas as pd
import soundfile as sf
from tqdm import tqdm

from config import TORGO_DIR, METADATA_FILE


def collect_dataset():
    """Сбор метаданных аудиозаписей TORGO."""

    if not TORGO_DIR.is_dir():
        raise FileNotFoundError(
            f"Датасет не найден: {TORGO_DIR}"
        )

    records = []

    speakers = sorted(
        folder for folder in TORGO_DIR.iterdir()
        if folder.is_dir()
        and re.fullmatch(r"[FM]C?\d+", folder.name)
    )

    for speaker in tqdm(speakers, desc="Processing speakers"):

        speaker_id = speaker.name

        gender = (
            "female" if speaker_id.startswith("F")
            else "male"
        )

        diagnosis = (
            "control" if "C" in speaker_id
            else "dysarthria"
        )

        sessions = sorted(speaker.glob("Session*"))

        for session in sessions:

            if not session.is_dir():
                continue

            for mic_type in ["arrayMic", "headMic"]:

                audio_dir = session / f"wav_{mic_type}"

                if not audio_dir.exists():
                    continue

                for audio_path in sorted(audio_dir.iterdir()):

                    if audio_path.suffix.lower() != ".wav":
                        continue

                    file_id = audio_path.stem

                    prompt_path = (
                        session / "prompts" / f"{file_id}.txt"
                    )

                    phn_path = (
                        session / "phn_arrayMic" / f"{file_id}.PHN"
                    )

                    prompt = ""

                    if prompt_path.exists():
                        prompt = prompt_path.read_text(
                            encoding="utf-8-sig",
                            errors="replace"
                        ).strip()

                    try:
                        info = sf.info(str(audio_path))

                        records.append({
                            "speaker_id": speaker_id,
                            "gender": gender,
                            "diagnosis": diagnosis,
                            "session": session.name,
                            "file_id": file_id,
                            "microphone": mic_type,
                            "audio_path": str(audio_path),
                            "prompt": prompt,
                            "prompt_path": (
                                str(prompt_path)
                                if prompt_path.exists()
                                else None
                            ),
                            "phn_path": (
                                str(phn_path)
                                if phn_path.exists()
                                and mic_type == "arrayMic"
                                else None
                            ),
                            "sample_rate": info.samplerate,
                            "channels": info.channels,
                            "subtype": info.subtype,
                            "frames": info.frames,
                            "duration": info.duration,
                        })

                    except Exception as error:
                        print(
                            f"Error: {audio_path}: {error}"
                        )

    return pd.DataFrame(records)


def save_metadata(df):
    """Сохранение метаданных в CSV."""

    METADATA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        METADATA_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nMetadata saved: {METADATA_FILE}")


def print_statistics(df):
    """Вывод общей статистики датасета."""

    if df.empty:
        print("No audio files found.")
        return

    print("\n========== DATASET STATISTICS ==========")

    print(f"Speakers: {df['speaker_id'].nunique()}")
    print(f"Audio files: {len(df)}")

    print(
        f"Total duration: "
        f"{df['duration'].sum() / 3600:.2f} hours"
    )

    print("\nFiles by speaker:")
    print(df["speaker_id"].value_counts())

    print("\nFiles by diagnosis:")
    print(df["diagnosis"].value_counts())

    print("\nSample rates:")
    print(df["sample_rate"].value_counts())

    print("\nAudio channels:")
    print(df["channels"].value_counts())

    print("\nAudio subtypes:")
    print(df["subtype"].value_counts())

    print("\nMicrophone types:")
    print(df["microphone"].value_counts())

    print("\nFiles with prompts:")
    print(df["prompt_path"].notna().sum())

    print("\nFiles with phoneme annotations:")
    print(df["phn_path"].notna().sum())

    print("\nEmpty audio files:")
    print((df["frames"] == 0).sum())

    print("\nDuration statistics (seconds):")
    print(df["duration"].describe())