import io
import zipfile

import pandas as pd
import pytest

from data_loader import extract_csv
from data_preprocessing import preprocess_data


def archive(*names):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zip_file:
        for name in names:
            zip_file.writestr(name, "a,b\n1,2\n")
    return buffer.getvalue()


def test_extracts_the_csv_file():
    assert extract_csv(archive("ai4i2020.csv")) == b"a,b\n1,2\n"


@pytest.mark.parametrize("names", [[], ["readme.txt"], ["a.csv", "b.csv"]])
def test_rejects_unexpected_archives(names):
    with pytest.raises(ValueError, match="Expected one CSV"):
        extract_csv(archive(*names))


def machine(**changes):
    values = {
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }
    return pd.DataFrame([values | changes])


@pytest.mark.parametrize(
    ("changes", "violated"),
    [
        ({}, set()),
        ({"Process temperature [K]": 308.5, "Rotational speed [rpm]": 1379}, {"HDF"}),
        ({"Process temperature [K]": 308.5, "Rotational speed [rpm]": 1380}, set()),
        ({"Torque [Nm]": 20.0}, {"PWF"}),  # 3142 W
        ({"Torque [Nm]": 60.0}, {"PWF"}),  # 9425 W
        ({"Torque [Nm]": 50.0, "Tool wear [min]": 230}, {"OSF"}),  # 11500 minNm
        ({"Torque [Nm]": 50.0, "Tool wear [min]": 230, "Type": "M"}, set()),
        ({"Torque [Nm]": 55.0, "Tool wear [min]": 240, "Type": "H"}, {"OSF"}),  # 13200 minNm
    ],
)
def test_failure_rules(changes, violated):
    row = preprocess_data(machine(**changes)).iloc[0]
    assert {rule for rule in ("HDF", "PWF", "OSF") if row[f"{rule}_condition"]} == violated


def test_preprocessing_keeps_the_original_unchanged():
    df = machine()
    preprocess_data(df)
    assert "power" not in df
