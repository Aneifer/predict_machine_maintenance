import pytest

import monitor
from train_model import FAILURE_MODES, FEATURES, RULES, TARGET, evaluate, split_data, train


@pytest.fixture(scope="module")
def trained(processed):
    training, test = split_data(processed)
    return train(training), training, test


def test_model_does_not_see_the_answer():
    assert not {TARGET, *FAILURE_MODES, *RULES} & set(FEATURES)


def test_split_keeps_rows_apart_and_the_share_of_failures(processed):
    training, test = split_data(processed)
    assert not set(training.index) & set(test.index)
    assert training[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.002)


def test_model_finds_most_failures(trained):
    model, _, test = trained
    metrics = evaluate(model, test)
    result = metrics["model"]
    assert result["found"] + result["missed"] == metrics["failures"]
    assert result["recall"] > 0.8
    assert result["precision"] > 0.6


def test_monitoring_explains_alarms(trained, raw):
    model, _, test = trained
    result = monitor.monitor(model, raw.loc[test.index])
    assert result["failure_risk"].is_monotonic_decreasing
    top = result.iloc[0]
    assert top["alarm"]
    assert top["violated_rules"]
