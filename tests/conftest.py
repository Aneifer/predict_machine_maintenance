import numpy as np
import pandas as pd
import pytest

from data_preprocessing import preprocess_data


@pytest.fixture(scope="session")
def raw():
    """Fictional sensor values in the format of the dataset."""
    rng = np.random.default_rng(0)
    n = 3000
    air = rng.normal(300, 2, n)
    speed = rng.normal(1540, 180, n).clip(1170, 2900)
    return pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1]),
            "Air temperature [K]": air,
            "Process temperature [K]": air + rng.normal(10, 1, n),
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": (60000 / speed + rng.normal(0, 5, n)).clip(4, 76),
            "Tool wear [min]": rng.integers(0, 250, n),
        }
    )


@pytest.fixture(scope="session")
def processed(raw):
    """The same values with failures that follow the known rules, plus some random ones."""
    df = preprocess_data(raw)
    df["TWF"] = 0
    df["RNF"] = (np.random.default_rng(1).random(len(df)) < 0.002).astype(int)
    for mode in ("HDF", "PWF", "OSF"):
        df[mode] = df[f"{mode}_condition"].astype(int)
    df["Machine failure"] = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    return df
