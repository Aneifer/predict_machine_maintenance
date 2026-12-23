"""Condition-based monitoring: rate the failure risk for current sensor values."""

import argparse

import joblib
import pandas as pd

from data_preprocessing import preprocess_data
from train_model import FEATURES, MODEL_PATH, RULES


def monitor(model, measurements: pd.DataFrame) -> pd.DataFrame:
    """Add the risk, the alarm and the violated rules to the measurements."""
    df = preprocess_data(measurements)
    result = measurements.copy()
    result["failure_risk"] = model.predict_proba(df[FEATURES])[:, 1].round(3)
    result["alarm"] = model.predict(df[FEATURES]).astype(bool)
    result["violated_rules"] = [
        ", ".join(rule.removesuffix("_condition") for rule in RULES if row[rule])
        for _, row in df[RULES].iterrows()
    ]
    return result.sort_values("failure_risk", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="file with the same sensor columns as the dataset")
    args = parser.parse_args()
    result = monitor(joblib.load(MODEL_PATH), pd.read_csv(args.csv))
    print(result[["failure_risk", "alarm", "violated_rules"]].head(20).to_string())


if __name__ == "__main__":
    main()
