"""Metadata of the available data sets, kept next to their loading functions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy.typing as npt
import pandas as pd

SurvivalData: TypeAlias = tuple[pd.DataFrame, npt.NDArray[Any]]
Loader: TypeAlias = Callable[..., SurvivalData]


@dataclass(frozen=True, kw_only=True)
class DatasetInfo:
    """
    Description of a data set.

    Attributes:
        name: Identifier to pass to `load_dataset`.
        title: Short description of the subjects.
        time: What the `time` field measures, including its unit.
        event: What it means when the `event` field is true.
        n_samples: Number of rows.
        n_features: Number of columns in `X`.
        n_events: Number of samples that are not censored.
        source: URL of the original publication or data.
        license: License of the data, or the package that provides it.
        features: Explanation of features that are not self-explanatory.
        notes: Things to be aware of when using the data.
        loader: Function that loads the data.
    """

    name: str
    title: str
    time: str
    event: str
    n_samples: int
    n_features: int
    n_events: int
    source: str
    license: str
    features: Mapping[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    loader: Loader = field(repr=False)

    @property
    def event_rate(self) -> float:
        """Fraction of the samples that is not censored."""
        return self.n_events / self.n_samples


REGISTRY: dict[str, DatasetInfo] = {}


def register(name: str, **info: Any) -> Callable[[Loader], Loader]:
    """Make the decorated loading function available under `name`."""

    def decorator(loader: Loader) -> Loader:
        if name in REGISTRY:
            raise ValueError(f"Data set {name} is already registered")
        REGISTRY[name] = DatasetInfo(name=name, loader=loader, **info)
        return loader

    return decorator


def get(name: str) -> DatasetInfo:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown data set name {name}, choose one of {', '.join(REGISTRY)}"
        ) from None
