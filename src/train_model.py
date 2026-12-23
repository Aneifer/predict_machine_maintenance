"""Train and evaluate a model that predicts machine failures from sensor values."""

import json

import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from data_preprocessing import PROCESSED_DATA, PROJECT_DIR

MODEL_PATH = PROJECT_DIR / "models/failure_model.joblib"
METRICS_PATH = PROJECT_DIR / "reports/metrics.json"

TARGET = "Machine failure"
# Only known after a failure, so the model must not use them.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
RULES = ["HDF_condition", "PWF_condition", "OSF_condition"]
SENSORS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "delta_temp",
    "power",
    "overstrain",
]
FEATURES = ["Type", *SENSORS]


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set 20 % of the data aside for the evaluation, with the same share of failures."""
    return train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=42)


def train(df: pd.DataFrame) -> TunedThresholdClassifierCV:
    """Train the model and choose the alarm threshold by cross-validation."""
    classifier = make_pipeline(
        make_column_transformer(
            (OrdinalEncoder(categories=[["L", "M", "H"]]), ["Type"]),
            remainder="passthrough",
        ),
        HistGradientBoostingClassifier(random_state=42),
    )
    # F2 weighs a missed failure more than a false alarm.
    model = TunedThresholdClassifierCV(classifier, scoring=make_scorer(fbeta_score, beta=2), cv=5)
    return model.fit(df[FEATURES], df[TARGET])


def rate(actual: pd.Series, alarm: pd.Series) -> dict[str, float | int]:
    """Summarise how good a set of alarms is."""
    _, false_alarms, missed, found = confusion_matrix(actual, alarm).ravel()
    return {
        "precision": round(precision_score(actual, alarm, zero_division=0), 3),
        "recall": round(recall_score(actual, alarm), 3),
        "found": int(found),
        "missed": int(missed),
        "false_alarms": int(false_alarms),
    }


def evaluate(model: TunedThresholdClassifierCV, df: pd.DataFrame) -> dict:
    """Compare the model with the three known rules on unseen data."""
    alarm = pd.Series(model.predict(df[FEATURES]), index=df.index)
    risk = model.predict_proba(df[FEATURES])[:, 1]
    return {
        "machines": len(df),
        "failures": int(df[TARGET].sum()),
        "threshold": round(float(model.best_threshold_), 3),
        "average_precision": round(average_precision_score(df[TARGET], risk), 3),
        "model": rate(df[TARGET], alarm),
        "rules": rate(df[TARGET], df[RULES].any(axis=1).astype(int)),
        "found_by_failure_mode": {
            mode: f"{int(alarm[df[mode] == 1].sum())} of {int(df[mode].sum())}"
            for mode in FAILURE_MODES
        },
    }


def main() -> None:
    training, test = split_data(pd.read_csv(PROCESSED_DATA))
    model = train(training)
    metrics = evaluate(model, test)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
