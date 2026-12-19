"""Dataset downloading and loading utilities for Stroke Prediction Dataset."""

from pathlib import Path
import shutil
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CSV_PATH = RAW_DATA_DIR / "healthcare-dataset-stroke-data.csv"
KAGGLE_DATASET_SLUG = "fedesoriano/stroke-prediction-dataset"
KAGGLE_DATASET_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET_SLUG}"

TARGET_COL = "stroke"
ID_COL = "id"

NUMERIC_FEATURES = ["age", "avg_glucose_level", "bmi"]
BINARY_FEATURES = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def download_dataset(force: bool = False) -> Path:
    """Download Stroke Prediction Dataset from Kaggle via kagglehub into data/raw/."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV_PATH.exists() and not force:
        return RAW_CSV_PATH

    import kagglehub

    downloaded_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    csv_candidates = list(downloaded_dir.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(
            f"No CSV file found in Kaggle download directory: {downloaded_dir}"
        )

    source_csv = csv_candidates[0]
    shutil.copy2(source_csv, RAW_CSV_PATH)
    return RAW_CSV_PATH


def load_raw_data(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the raw stroke dataset CSV."""
    path = Path(csv_path) if csv_path else RAW_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python -m src.data_loader` to download it "
            f"or place healthcare-dataset-stroke-data.csv from {KAGGLE_DATASET_URL} into data/raw/."
        )
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    out_path = download_dataset()
    df = load_raw_data(out_path)
    print(f"Dataset ready at: {out_path}")
    print(f"Shape: {df.shape}")
    print(df.head(3))
