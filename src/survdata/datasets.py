__author__ = "Christian Marius Lillelund"
__author_email__ = "chr1000@gmail.com"

from importlib import resources
from typing import Dict, Callable, Tuple

import numpy as np
import pandas as pd
import rdata
import shap
from sksurv import datasets

RESOURCE_PACKAGE = "survdata"
LAST_OBSERVED_YEAR = 2007


def _open_resource(name: str):
    return resources.files(RESOURCE_PACKAGE).joinpath(name).open("rb")


def convert_to_structured(time, event, time_format: str = "f8") -> np.typing.NDArray:
    default_dtypes = {"names": ("event", "time"), "formats": ("bool", time_format)}
    concat = list(zip(event, time))
    return np.array(concat, dtype=default_dtypes)


def load_aids_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load and return the AIDS Clinical Trial dataset

    https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/
    """
    X, y = datasets.load_aids()
    X = pd.DataFrame(X)
    y = convert_to_structured(y["time"], y["censor"])
    return X, y


def load_flchain_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load and return assay of serum free light chain for 7874 subjects.

    The cause of death (`chapter`) is left out, as it is only known for subjects who died.

    Primary source: https://doi.org/10.1016/j.mayocp.2012.03.009
    """
    X, y = datasets.load_flchain()
    X = pd.DataFrame(X).drop(columns="chapter")
    y = convert_to_structured(y["futime"], y["death"])
    return X, y


def _load_and_prepare_freclaimset3fire9207() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    name = "freclaimset3fire9207"
    with _open_resource(f"{name}.rda") as resource:
        read_result = rdata.read_rda(
            resource,
            constructor_dict=rdata.conversion.DEFAULT_CLASS_MAP
            | {"Date": lambda raw, _: pd.to_datetime(raw, unit="D")},
        )
    df = read_result[name]

    epsilon = 1e-3
    total_paid = df["paid_Y0"]
    last_estimate = df["inc_Y0"]
    probably_finalized = (total_paid - last_estimate).abs() < epsilon

    paid_cols = df.columns.str.startswith("paid_Y")
    inc_cols = df.columns.str.startswith("inc_Y")

    X = df.loc[:, ~paid_cols & ~inc_cols]
    X = X.rename(columns={c: str(c) for c in X.columns})
    categorical = X.columns != "OccurDate"
    X.loc[:, categorical] = X.loc[:, categorical].astype("category")
    X["OccurDate"] = X["OccurDate"].dt.date

    assert not probably_finalized[df.loc[:, paid_cols].eq(0).all(axis=1)].any()

    return df, X, probably_finalized


def _settlement_duration(paid, occurrence_year, finalized) -> np.typing.NDArray:
    """
    Years from occurrence until the last payment, or until the end of observation.

    Columns of `paid` hold the cumulative amount paid at the end of consecutive years,
    the last one being LAST_OBSERVED_YEAR. Claims that are not finalized are censored at
    LAST_OBSERVED_YEAR, because that is when they were last known to be open.
    """
    paid_in_year = np.diff(paid, axis=1, prepend=0.0) > 0
    years_since_payment = paid_in_year[:, ::-1].argmax(axis=1)
    end_year = np.where(
        finalized, LAST_OBSERVED_YEAR - years_since_payment, LAST_OBSERVED_YEAR
    )
    return end_year - occurrence_year


def load_freclaimset3fire9207_duration() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load a duration-focused tranformation of the freclaimset3fire9207 data set.

    For modeling how long it takes to process claims: the number of years between the
    occurrence of a claim and its last payment. Claims that are still open are censored at
    the end of 2007, the last year in the data.

    https://web.archive.org/web/20260108180915/https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    df, X, probably_finalized = _load_and_prepare_freclaimset3fire9207()

    paid = df[[f"paid_Y{years_ago}" for years_ago in range(15, -1, -1)]]
    duration = _settlement_duration(
        paid.to_numpy(), df["OccurDate"].dt.year.to_numpy(), probably_finalized
    )
    y = convert_to_structured(duration, probably_finalized)

    return X, y


def load_freclaimset3fire9207_height() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load a loss-focused tranformation of the freclaimset3fire9207 data set.

    For modeling how much will be paid in total until the claim is fully processed.

    https://web.archive.org/web/20260108180915/https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    df, X, probably_finalized = _load_and_prepare_freclaimset3fire9207()
    total_paid = df["paid_Y0"]
    y = convert_to_structured(total_paid, probably_finalized)

    return X, y


def load_gbsg2_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load and return the German Breast Cancer Study Group 2 dataset

    Primary source: http://ascopubs.org/doi/abs/10.1200/jco.1994.12.10.2086
    """
    X, y = datasets.load_gbsg2()
    X = pd.DataFrame(X)
    y = convert_to_structured(y["time"], y["cens"])
    return X, y


def load_lossalaefull_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load the lossalaefull dataset.

    Claims with an indemnity payment and an allocated loss adjustment expense.

    Primary source: Frees, E. W. and Valdez, E. A. (1998) Understanding relationships using copulas. North American
    Actuarial Journal, 2, 1–15, doi:10.1080/10920277.1998.10595749.

    https://web.archive.org/web/20260108182026/https://dutangc.github.io/CASdatasets/reference/lossalae.html
    """
    name = "lossalaefull"
    with _open_resource(f"{name}.rda") as resource:
        read_result = rdata.read_rda(resource)
    X = read_result[name]

    time = X.pop("Loss")
    event = ~X.pop("Censored").astype("bool")

    X = X.astype("float").fillna(np.nan)
    y = convert_to_structured(time, event)

    return X, y

def load_metabric_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load the METABRIC (The Molecular Taxonomy of Breast Cancer International Consortium) dataset

    From the DeepSurv paper: https://arxiv.org/abs/1606.00931
    """
    with _open_resource("metabric.feather") as resource:
        data = pd.read_feather(resource)

    outcomes = data.copy()
    outcomes["event"] = data["event"]
    outcomes["time"] = data["duration"]
    outcomes = outcomes[["event", "time"]]

    num_feats = ["x0", "x1", "x2", "x3", "x8"] + ["x4", "x5", "x6", "x7"]

    X = pd.DataFrame(data[num_feats])
    y = convert_to_structured(outcomes["time"], outcomes["event"])
    return X, y


def load_nhanes_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load a nicely packaged version of NHANES I data with survival times as labels.

    https://web.archive.org/web/20260108183811/https://shap.readthedocs.io/en/latest/generated/shap.datasets.nhanesi.html
    """
    nhanes_X, nhanes_y = shap.datasets.nhanesi()
    X = pd.DataFrame(nhanes_X)
    event = np.array([True if x > 0 else False for x in nhanes_y])
    time = np.array(abs(nhanes_y))
    y = convert_to_structured(time, event)
    return X, y


def load_seer_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load data about breast cancer patients from the SEER Program of the NCI (2017).

    Primary source: https://web.archive.org/web/20260108190848/https://www.kaggle.com/code/jnegrini/breast-cancer-dataset
    """
    with _open_resource("seer.csv") as resource:
        data = pd.read_csv(resource)

    outcomes = data.copy()
    outcomes["event"] = data["Status"].eq("Dead")
    outcomes["time"] = data["Survival Months"]
    outcomes = outcomes[["event", "time"]]

    data = data.drop(["Status", "Survival Months"], axis=1)

    X = pd.DataFrame(data)
    y = convert_to_structured(outcomes["time"], outcomes["event"])
    return X, y


def load_support_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load Study to Understand Prognoses Preferences Outcomes and Risks of Treatment data.

    From the DeepSurv paper: https://arxiv.org/abs/1606.00931
    """
    with _open_resource("support.feather") as resource:
        data = pd.read_feather(resource)

    outcomes = data.copy()
    outcomes["event"] = data["event"]
    outcomes["time"] = data["duration"]
    outcomes = outcomes[["event", "time"]]

    feats = [
        "x0",
        "x1",
        "x2",
        "x3",
        "x4",
        "x5",
        "x6",
        "x7",
        "x8",
        "x9",
        "x10",
        "x11",
        "x12",
        "x13",
    ]

    X = pd.DataFrame(data[feats])
    y = convert_to_structured(outcomes["time"], outcomes["event"])
    return X, y


def load_veterans_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load data from the Veterans' Administration Lung Cancer Trial.

    The Statistical Analysis of Failure Time Data, by John D. Kalbfleisch, Ross L. Prentice, 26 August 2002.
    Print ISBN:9780471363576 |Online ISBN:9781118032985 |DOI:10.1002/9781118032985
    """
    X, y = datasets.load_veterans_lung_cancer()
    X = pd.DataFrame(X)
    y = convert_to_structured(y["Survival_in_days"], y["Status"])
    return X, y


def load_whas500_dataset() -> Tuple[pd.DataFrame, np.typing.NDArray]:
    """
    Load the Worcester Heart Attack Study dataset.

    https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/
    """
    X, y = datasets.load_whas500()
    X = pd.DataFrame(X)
    y = convert_to_structured(y["lenfol"], y["fstat"])
    return X, y


_DATASETS: Dict[str, Callable[[], Tuple[pd.DataFrame, np.typing.NDArray]]] = {
    "aids": load_aids_dataset,
    "flchain": load_flchain_dataset,
    "freclaimset3fire9207_duration": load_freclaimset3fire9207_duration,
    "freclaimset3fire9207_height": load_freclaimset3fire9207_height,
    "gbsg2": load_gbsg2_dataset,
    "lossalaefull": load_lossalaefull_dataset,
    "metabric": load_metabric_dataset,
    "nhanes": load_nhanes_dataset,
    "seer": load_seer_dataset,
    "support": load_support_dataset,
    "veterans": load_veterans_dataset,
    "whas500": load_whas500_dataset,
}


def _load_dataset(name: str) -> Tuple[pd.DataFrame, np.typing.NDArray]:
    loader = _DATASETS.get(name)
    if loader is not None:
        return loader()

    raise ValueError(
        f"Unknown data set name {name}, choose one of {', '.join(_DATASETS)}"
    )
