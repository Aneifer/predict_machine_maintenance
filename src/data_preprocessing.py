"""Add the values that decide about failures according to the dataset description."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA = PROJECT_DIR / "data/raw/predictive_maintenance_raw_data.csv"
PROCESSED_DATA = PROJECT_DIR / "data/processed/processed_data.csv"

OVERSTRAIN_LIMITS = {"L": 11000, "M": 12000, "H": 13000}  # minNm per product type


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["delta_temp"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["power"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2 * np.pi / 60)  # W
    df["overstrain"] = df["Tool wear [min]"] * df["Torque [Nm]"]  # minNm

    # Heat dissipation failure, power failure, overstrain failure
    df["HDF_condition"] = (df["delta_temp"] < 8.6) & (df["Rotational speed [rpm]"] < 1380)
    df["PWF_condition"] = (df["power"] < 3500) | (df["power"] > 9000)
    df["OSF_condition"] = df["overstrain"] > df["Type"].map(OVERSTRAIN_LIMITS)
    return df


if __name__ == "__main__":
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    preprocess_data(pd.read_csv(RAW_DATA)).to_csv(PROCESSED_DATA, index=False)
    print(f"Saved to {PROCESSED_DATA}")
