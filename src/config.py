from pathlib import Path

# Коренева директорія проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Шляхи до даних
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "openweather_dataset.csv"
DWH_DIR = DATA_DIR / "dwh"
DWH_DB_PATH = DWH_DIR / "weather_dwh.db"
ANALYTICS_DIR = DATA_DIR / "analytics"

# Рядок підключення до бази даних SQLite
DWH_URI = f"sqlite:///{DWH_DB_PATH.as_posix()}"

# Шляхи для збереження графіків та моделей
OUTPUT_DIR = BASE_DIR / "output"
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = OUTPUT_DIR / "models"