"""Checks that hold for every data set."""

from datetime import date
from functools import cache

import numpy as np
import pandas as pd
import pytest

from survdata import AVAILABLE_DATASETS, dataset_info, load_dataset

# Minimum, maximum and sum of the times, to detect unintended changes.
TIMES = {
    "aids": (1, 364, 264941),
    "breast_cancer": (125, 9108, 782957),
    "eusavingulnops": (28, 3287, 23689076),
    "flchain": (0, 5215, 28827047),
    "freclaimset3dam9207_duration": (0, 15, 67342),
    "freclaimset3dam9207_height": (0, 2338115.46, 957480304.4),
    "freclaimset3fire9207_duration": (0, 15, 57142),
    "freclaimset3fire9207_height": (0, 28362979.83, 4092777799),
    "gbsg": (0.2628336847, 87.35934448, 99305.21564),
    "gbsg2": (8, 2659, 771400),
    "lossalaefull": (10, 2173595, 61812637),
    "metabric": (0, 355.2000122, 238047.8335),
    "nhanes": (0.08333333333, 22.08333333, 231494.9167),
    "seer": (1, 107, 286903),
    "support": (3, 2029, 4246932),
    "uslapseagent": (0.01, 62.09, 887110.52),
    "veterans": (1, 999, 16663),
    "whas500": (1, 2358, 441218),
}

load = cache(load_dataset)
every_dataset = pytest.mark.parametrize("name", AVAILABLE_DATASETS)


def outcome_revealed_by(feature: pd.Series, event: pd.Series) -> float:
    """
    How well a feature predicts the event through its most common values.

    Returns the balanced accuracy when predicting the most likely outcome, relative to the
    event rate, for every common value. Missing is a value too. All other values are
    grouped, so that unique values are not seen as predictive.
    """
    values = feature.astype("object").where(feature.notna(), "missing")
    counts = values.value_counts()
    common = counts.index[counts >= 0.01 * len(values)]
    values = values.where(values.isin(common), "other").astype(str)
    predicted = event.groupby(values).transform("mean") > event.mean()
    return float((predicted[event].mean() + (~predicted[~event]).mean()) / 2)


@every_dataset
def test_matches_info(name: str) -> None:
    X, y = load(name)
    info = dataset_info(name)

    assert X.shape == (info.n_samples, info.n_features)
    assert y.shape == (info.n_samples,)
    assert y["event"].sum() == info.n_events


@every_dataset
def test_outcomes(name: str) -> None:
    _, y = load(name)

    assert y.dtype == np.dtype([("event", "bool"), ("time", "f8")])
    assert np.isfinite(y["time"]).all()
    assert (y["time"] >= 0).all()
    assert 0 < y["event"].mean() < 1
    actual = (y["time"].min(), y["time"].max(), y["time"].sum())
    assert actual == pytest.approx(TIMES[name])


@every_dataset
def test_features(name: str) -> None:
    X, _ = load(name)

    assert X.index.equals(pd.RangeIndex(len(X)))
    assert X.columns.is_unique
    assert all(type(column) is str for column in X.columns)
    assert all(column == column.strip() for column in X.columns)
    for column, values in X.items():
        is_date = all(type(value) is date for value in values.head())
        is_categorical = isinstance(values.dtype, pd.CategoricalDtype)
        assert is_date or is_categorical or pd.api.types.is_numeric_dtype(values), column


@every_dataset
def test_features_do_not_reveal_outcome(name: str) -> None:
    X, y = load(name)
    event = pd.Series(y["event"])

    revealed = {column: outcome_revealed_by(X[column], event) for column in X}

    assert {column: score for column, score in revealed.items() if score > 0.9} == {}


@every_dataset
def test_info_is_accurate(name: str) -> None:
    X, y = load(name)
    info = dataset_info(name)
    notes = " ".join(info.notes)

    assert set(info.features) - {"X..."} <= set(X.columns)
    assert ("zero" in notes) == (y["time"] == 0).any()
    assert info.source.startswith("https://")


def test_revealed_outcome_is_detected() -> None:
    event = pd.Series([True] * 50 + [False] * 50)
    only_known_after_event = pd.Series(["heart", "lung"] * 25 + [None] * 50)
    constant_if_censored = pd.Series([*np.linspace(1, 2, 50), *[-0.38] * 50])
    unrelated = pd.Series(["a", "b"] * 50)
    identifier = pd.Series(range(1000))

    assert outcome_revealed_by(only_known_after_event, event) == 1
    assert outcome_revealed_by(constant_if_censored, event) == 1
    assert outcome_revealed_by(unrelated, event) == 0.5
    assert outcome_revealed_by(identifier, pd.Series([True, False] * 500)) == 0.5


@pytest.mark.parametrize(
    ("name", "events"),
    [
        ("eusavingulnops", {"surrender": 7846, "claim": 195}),
        ("uslapseagent", {"surrender": 11098, "death": 1284, "other": 2482}),
    ],
)
def test_cause_specific_events(name: str, events: dict[str, int]) -> None:
    X_any, y_any = load_dataset(name)
    total = np.zeros(len(y_any), dtype="int")

    for cause, n_events in events.items():
        X, y = load_dataset(name, event=cause)
        assert y["event"].sum() == n_events
        np.testing.assert_array_equal(y["time"], y_any["time"])
        pd.testing.assert_frame_equal(X, X_any)
        total += y["event"]

    np.testing.assert_array_equal(total, y_any["event"].astype("int"))


@pytest.mark.parametrize("name", ["eusavingulnops", "uslapseagent"])
def test_unknown_event(name: str) -> None:
    with pytest.raises(ValueError, match="Unknown event nope, choose one of any, surr"):
        load_dataset(name, event="nope")


def test_claim_durations_and_heights_have_same_subjects() -> None:
    for claims in ("freclaimset3dam9207", "freclaimset3fire9207"):
        X_duration, y_duration = load(f"{claims}_duration")
        X_height, y_height = load(f"{claims}_height")
        pd.testing.assert_frame_equal(X_duration, X_height)
        np.testing.assert_array_equal(y_duration["event"], y_height["event"])
        # The duration until the last payment is only defined if there is a payment.
        assert (y_height["time"][y_height["event"]] > 0).all()


def test_open_claims_are_censored_at_end_of_2007() -> None:
    X, y = load("freclaimset3fire9207_duration")
    occurrence_year = pd.to_datetime(X["OccurDate"]).dt.year.to_numpy()
    end_year = occurrence_year + y["time"]

    assert (end_year[~y["event"]] == 2007).all()
    assert (end_year[y["event"]] <= 2007).all()


def test_metabric_and_support_names_are_plausible() -> None:
    """These names were determined by matching values, so guard against mixing them up."""
    metabric, _ = load("metabric")
    assert metabric["age"].between(20, 100).all()
    assert metabric["ERBB2"].median() > metabric["EGFR"].median()

    support, _ = load("support")
    assert support["age"].between(18, 102).all()
    assert support["sodium"].median() == 137
    assert support["white_blood_cell_count"].median() < 20
