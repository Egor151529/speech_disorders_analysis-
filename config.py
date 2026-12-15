from pathlib import Path

# Корневая директория проекта
BASE_DIR = Path(__file__).resolve().parent

# Директории данных
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
TORGO_DIR = RAW_DIR / "TORGO"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

# Директории результатов
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RESULTS_DIR / "models"

# Выходные файлы
METADATA_FILE = METADATA_DIR / "metadata.csv"
SEGMENTS_FILE = METADATA_DIR / "segments.csv"
FEATURES_FILE = RESULTS_DIR / "features.csv"

# Целевые параметры аудио
SAMPLE_RATE = 16000
BIT_DEPTH = 16
CHANNELS = 1
TARGET_LUFS = -23.0

# Воспроизводимость экспериментов
RANDOM_STATE = 42

# Создание необходимых директорий
for directory in [
    PROCESSED_DIR,
    METADATA_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    MODELS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# Параметры предобработки
PRIMARY_MICROPHONE = "arrayMic"

REMOVE_DC_OFFSET = True

# Параметры шумоподавления
NOISE_REDUCTION_ENABLED = True
NOISE_REDUCTION_STRENGTH = 0.3

# Параметры нормализации громкости
LOUDNESS_NORMALIZATION_ENABLED = True
TARGET_TRUE_PEAK = -1.0
TARGET_LRA = 7.0

# Минимальная длительность для попытки
# измерения интегральной громкости
MIN_LOUDNESS_DURATION = 0.4

# Отчёт о предобработке
PREPROCESSING_FILE = METADATA_DIR / "preprocessing.csv"

# Результаты анализа предобработки
COMPARISON_FILE = METADATA_DIR / "preprocessing_comparison.csv"

PREPROCESSING_PLOTS_DIR = PLOTS_DIR / "preprocessing"

PREPROCESSING_PLOTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Допустимое отклонение громкости
LOUDNESS_TOLERANCE = 1.0

# Количество примеров для визуализации
VISUALIZATION_SAMPLES = 5

# Запас по истинному пиковому уровню
TRUE_PEAK_MARGIN = 0.3

# Максимальное допустимое усиление, дБ
MAX_GAIN_DB = 30.0