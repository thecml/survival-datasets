import numpy as np
import pytest

from survdata import AVAILABLE_DATASETS, load_dataset
from survdata.datasets import _settlement_duration

# name: (samples, features, events, min time, max time)
EXPECTED = {
    "aids": (1151, 11, 96, 1, 364),
    "flchain": (7874, 8, 2169, 0, 5215),
    "freclaimset3fire9207_duration": (58056, 5, 53780, 0, 15),
    "freclaimset3fire9207_height": (58056, 5, 53780, 0, 28362979.83),
    "gbsg2": (686, 8, 299, 8, 2659),
    "lossalaefull": (1500, 2, 1466, 10, 2173595),
    "metabric": (1904, 9, 1103, 0, 355.2),
    "nhanes": (14264, 79, 4711, 1 / 12, 22 + 1 / 12),
    "seer": (4024, 14, 616, 1, 107),
    "support": (8873, 14, 6036, 3, 2029),
    "veterans": (137, 6, 128, 1, 999),
    "whas500": (500, 14, 215, 1, 2358),
}


def test_all_datasets_have_expectations():
    assert set(AVAILABLE_DATASETS) == set(EXPECTED)


@pytest.mark.parametrize("name", AVAILABLE_DATASETS)
def test_load_dataset(name):
    samples, features, events, min_time, max_time = EXPECTED[name]

    X, y = load_dataset(name)

    assert X.shape == (samples, features)
    assert y.shape == (samples,)
    assert y.dtype == np.dtype([("event", "bool"), ("time", "f8")])
    assert y["event"].sum() == events
    assert y["time"].min() == pytest.approx(min_time)
    assert y["time"].max() == pytest.approx(max_time)


def test_flchain_excludes_cause_of_death():
    X, _ = load_dataset("flchain")
    assert "chapter" not in X.columns


def test_unknown_dataset():
    with pytest.raises(ValueError, match="Unknown data set name nope"):
        load_dataset("nope")


def test_settlement_duration():
    # Cumulative amounts paid at the end of 2004, 2005, 2006 and 2007.
    paid = np.array(
        [
            [5.0, 5.0, 5.0, 5.0],  # paid once, in the first year
            [0.0, 5.0, 5.0, 5.0],  # paid once, later
            [1.0, 2.0, 2.0, 3.0],  # paid several times: the last payment counts
            [1.0, 2.0, 1.5, 1.5],  # a recovery is not a payment
            [1.0, 1.0, 1.0, 1.0],  # still open: censored at the end of 2007
            [0.0, 0.0, 0.0, 0.0],  # still open, nothing paid yet
        ]
    )
    occurrence_year = np.array([2004, 2004, 2004, 2004, 2004, 2006])
    finalized = np.array([True, True, True, True, False, False])

    duration = _settlement_duration(paid, occurrence_year, finalized)

    assert duration.tolist() == [0, 1, 3, 1, 3, 1]
