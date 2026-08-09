"""Load the graduate admission dataset."""

from pathlib import Path

import pandas as pd

from .decorators import log_function


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Admission.csv"
REQUIRED_COLUMNS = [
    "Serial_No",
    "GRE_Score",
    "TOEFL_Score",
    "University_Rating",
    "SOP",
    "LOR",
    "CGPA",
    "Research",
    "Admit_Chance",
]


@log_function
def load_data(path=DATA_PATH):
    """Load the CSV file and check its required columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing dataset columns: {', '.join(missing)}")
    if data[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("The admission dataset contains missing values.")
    return data[REQUIRED_COLUMNS]
