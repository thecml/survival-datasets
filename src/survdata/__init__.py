"""Ready-to-use data sets for survival analysis."""

from importlib.metadata import version

from . import datasets
from ._registry import REGISTRY, DatasetInfo, SurvivalData, get

__version__ = version("survival-datasets")

__all__ = [
    "AVAILABLE_DATASETS",
    "DatasetInfo",
    "__version__",
    "dataset_info",
    "datasets",
    "load_dataset",
]

AVAILABLE_DATASETS: list[str] = list(REGISTRY)


def load_dataset(name: str, **options: str) -> SurvivalData:
    """
    Load a data set by name.

    Args:
        name: One of `AVAILABLE_DATASETS`.
        options: Passed on to the loading function of the data set. Most data sets have
            no options; see the functions in `survdata.datasets`.

    Returns:
        The features `X` as a data frame, and the outcomes `y` as a structured array with
        the fields `event` (bool, false if censored) and `time` (float).

    Raises:
        ValueError: If there is no data set with this name.
    """
    return get(name).loader(**options)


def dataset_info(name: str) -> DatasetInfo:
    """
    Describe a data set without loading it.

    Raises:
        ValueError: If there is no data set with this name.
    """
    return get(name)
