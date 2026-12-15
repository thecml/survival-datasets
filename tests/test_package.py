import subprocess
import sys
from importlib import resources
from importlib.metadata import metadata, version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest

import survdata
from survdata._registry import register
from survdata.datasets import _settlement_duration, convert_to_structured

ROOT = Path(__file__).resolve().parent.parent


def test_settlement_duration() -> None:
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


def test_convert_to_structured() -> None:
    y = convert_to_structured([1, 2.5], [1, 0])

    assert y.dtype == np.dtype([("event", "bool"), ("time", "f8")])
    assert y.tolist() == [(True, 1.0), (False, 2.5)]


def test_convert_to_structured_with_different_lengths() -> None:
    with pytest.raises(ValueError, match=r"got shapes \(2,\) and \(1,\)"):
        convert_to_structured([1, 2], [True])


def test_unknown_dataset() -> None:
    with pytest.raises(
        ValueError, match="Unknown data set name nope, choose one of aids"
    ):
        survdata.load_dataset("nope")
    with pytest.raises(ValueError, match="Unknown data set name nope"):
        survdata.dataset_info("nope")


def test_names_are_unique() -> None:
    with pytest.raises(ValueError, match="aids is already registered"):
        register("aids")(survdata.datasets.load_aids_dataset)


def test_available_datasets_are_sorted() -> None:
    assert sorted(survdata.AVAILABLE_DATASETS) == survdata.AVAILABLE_DATASETS


def test_every_loading_function_is_registered() -> None:
    functions = {name for name in dir(survdata.datasets) if name.startswith("load_")}
    registered = {
        survdata.dataset_info(name).loader.__name__
        for name in survdata.AVAILABLE_DATASETS
    }
    assert functions == registered


def test_import_is_lazy() -> None:
    code = "import sys, survdata; sys.exit('sksurv' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_version() -> None:
    assert survdata.__version__ == version("survival-datasets")


def test_distribution_is_complete() -> None:
    files = resources.files("survdata")
    assert files.joinpath("py.typed").is_file()
    expression = metadata("survival-datasets")["License-Expression"]
    assert expression == "MIT AND GPL-2.0-or-later AND CC-BY-4.0"


def test_third_party_notices_cover_all_data() -> None:
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text("utf-8")
    data = resources.files("survdata").joinpath("data")
    for file in data.iterdir():
        assert f"`{file.name}`" in notices


def test_readme_is_up_to_date() -> None:
    spec = spec_from_file_location("update_readme", ROOT / "scripts/update_readme.py")
    assert spec is not None
    assert spec.loader is not None
    script = module_from_spec(spec)
    spec.loader.exec_module(script)

    readme = (ROOT / "README.md").read_text("utf-8")

    assert script.update(readme) == readme, "Run scripts/update_readme.py"
