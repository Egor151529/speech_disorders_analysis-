import numpy as np
import librosa


def spectral_subtraction(
    audio,
    sample_rate=16000,
    n_fft=512,
    hop_length=128,
    alpha=1.5,
    beta=0.02,
    noise_percentile=15
):
    """
    Шумоподавление методом спектрального вычитания.

    alpha — коэффициент вычитания шума.
    beta — нижний спектральный порог.
    noise_percentile — процент тихих кадров
    для оценки спектра шума.
    """

    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1:
        raise ValueError("Expected mono audio")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples")

    if len(audio) < n_fft:
        return audio.copy()

    if alpha < 0 or not 0 <= beta <= 1:
        raise ValueError("Invalid subtraction parameters")

    # Кратковременное преобразование Фурье
    stft = librosa.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hann",
        center=True
    )

    magnitude = np.abs(stft)

    phase = np.angle(stft)

    power = magnitude ** 2

    # Энергия каждого временного кадра
    frame_energy = np.mean(
        power,
        axis=0
    )

    # Выбор кадров с минимальной энергией
    threshold = np.percentile(
        frame_energy,
        noise_percentile
    )

    noise_mask = frame_energy <= threshold

    if not np.any(noise_mask):
        return audio.copy()

    # Оценка спектральной мощности шума
    noise_power = np.mean(
        power[:, noise_mask],
        axis=1,
        keepdims=True
    )

    # Спектральное вычитание
    clean_power = power - alpha * noise_power

    # Ограничение минимальной мощности
    clean_power = np.maximum(
        clean_power,
        beta * power
    )

    # Восстановление амплитудного спектра
    clean_magnitude = np.sqrt(clean_power)

    # Восстановление комплексного спектра
    clean_stft = clean_magnitude * np.exp(
        1j * phase
    )

    # Обратное преобразование Фурье
    clean_audio = librosa.istft(
        clean_stft,
        hop_length=hop_length,
        n_fft=n_fft,
        window="hann",
        center=True,
        length=len(audio)
    )

    return clean_audio
