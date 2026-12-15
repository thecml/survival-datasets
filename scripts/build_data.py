# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "h5py>=3.11",
#     "numpy>=2",
#     "pandas>=3",
#     "pyarrow>=18",
#     "rdata>=1.0",
#     "scipy>=1.13",
# ]
# ///
"""
Build the parquet files in src/survdata/data from their original sources.

Run with `uv run scripts/build_data.py`. Sources are pinned to a commit and verified
against a checksum. Downloads are cached in data-raw/downloads.

Only seer.csv is not built here: its source requires a login, so it is kept as obtained.
"""

import hashlib
import warnings
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
import pandas as pd
import rdata
from scipy.io import arff

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "data-raw" / "downloads"
OUTPUT = ROOT / "src" / "survdata" / "data"

GITHUB = "https://raw.githubusercontent.com"
CASDATASETS = (
    f"{GITHUB}/dutangc/CASdatasets/a609b07b3a72acde087e2aba54544f5ad30fbb79/data"
)
DEEPSURV = (
    f"{GITHUB}/jaredleekatzman/DeepSurv/41eed003e5b892c81e7855e400861fa7a2d9da4f"
    "/experiments/data"
)
SCIKIT_SURVIVAL = (
    f"{GITHUB}/sebp/scikit-survival/0a36ed3e1b6f1e220c4c8fa781b0bea1da994231"
    "/sksurv/datasets/data"
)
SHAP = f"{GITHUB}/shap/shap/f2ce12ae88a83ce8d90ee20082f0ec0e6ba3d603/data"

CHECKSUMS = {
    f"{CASDATASETS}/eusavingULnoPS.rda": (
        "b80e81e30b158b3fc7504c5593b4060e43f4b4c002d418d491388fe6874abc8c"
    ),
    f"{CASDATASETS}/freclaimset3dam9207.rda": (
        "a9b65d5ab6d4f2d6602d277bcdc100fc47aee600b746f6ef119f40573d5089b9"
    ),
    f"{CASDATASETS}/freclaimset3fire9207.rda": (
        "4d2ac53791ac47d59060edf9940a1ba76bbcf70c0357253feea123a67ec086e1"
    ),
    f"{CASDATASETS}/lossalaefull.rda": (
        "73d782344a4d3264eedeaa6590fcfdac60c888f116f6f4964f7c9932cd2a9a1b"
    ),
    f"{CASDATASETS}/uslapseagent.rda": (
        "6ad055616965c70d5918e97837d84c271507d9b4a75e1969cad1f1849f0debdd"
    ),
    f"{DEEPSURV}/gbsg/gbsg_cancer_train_test.h5": (
        "bd455f4395322a8b23040c15cedbef00ad51a447d02c95f1f1d686a6b196484b"
    ),
    f"{DEEPSURV}/metabric/metabric_IHC4_clinical_train_test.h5": (
        "e959131973c906c7e8b1e662c81160914768156a6da145a9bfed9b9ee8bf3e72"
    ),
    f"{DEEPSURV}/support/support_train_test.h5": (
        "e398f49930e4efc4ecd675a72ac547f0d1ae25ccf13f6a1024cded12ea88a83e"
    ),
    f"{SCIKIT_SURVIVAL}/actg320.arff": (
        "f0613690853c36fc7b9b936cfae4c95ba460b64df1989cc1ccc126b729eae455"
    ),
    f"{SCIKIT_SURVIVAL}/breast_cancer_GSE7390-metastasis.arff": (
        "233f4c1c06b2ee299fffcba0f9881f6ed66a3566ccbec30b5004f0d298b52570"
    ),
    f"{SCIKIT_SURVIVAL}/flchain.arff": (
        "bf2600ec437dd19071f73bdad82de681780457d1141ec36ed551b0026e6e5773"
    ),
    f"{SCIKIT_SURVIVAL}/GBSG2.arff": (
        "8c1ba1df4d80216b58695d6bbc9f51284664ab37124e101d56df089851645b04"
    ),
    f"{SCIKIT_SURVIVAL}/veteran.arff": (
        "71dbc9e235f3cc2ed10b3a254e39f985c092346d1c845736ed21b13fbe263456"
    ),
    f"{SCIKIT_SURVIVAL}/whas500.arff": (
        "f64040c91398875137822eca306a927208df6896808cd9764af7065722fa53d6"
    ),
    f"{SHAP}/NHANESI_X.csv": (
        "0fa1e524900008da254c365b501c96768e55b94858fdc4045886d887654a1ba8"
    ),
    f"{SHAP}/NHANESI_y.csv": (
        "70c8d6ab022e7b080752b339ee8edc991f2fd203c294b5ca55b36bcb902aab93"
    ),
}


def download(url: str) -> Path:
    path = DOWNLOADS / url.rsplit("/", 1)[1]
    if not path.exists():
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        with urlopen(url) as response:
            path.write_bytes(response.read())

    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != CHECKSUMS[url]:
        raise RuntimeError(f"Unexpected checksum {checksum} for {path} from {url}")
    return path


def read_casdatasets(name: str) -> pd.DataFrame:
    constructors = rdata.conversion.DEFAULT_CLASS_MAP | {
        "Date": lambda raw, _: pd.to_datetime(raw, unit="D"),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Missing constructor")
        data: pd.DataFrame = rdata.read_rda(
            download(f"{CASDATASETS}/{name}.rda"), constructor_dict=constructors
        )[name]
    data.columns = [str(column) for column in data.columns]
    return data.reset_index(drop=True)


def build_claim_settlements(name: str) -> pd.DataFrame:
    """Keep what is needed to derive the outcomes, without older loss estimates."""
    data = read_casdatasets(name)
    data["OccurDate"] = data["OccurDate"].dt.date
    features = ["NbEmployee", "NbSite", "Surface", "RiskCateg", "OccurDate"]
    paid = [f"paid_Y{years_ago}" for years_ago in range(15, -1, -1)]
    return data[[*features, *paid, "inc_Y0"]]


def build_lossalaefull() -> pd.DataFrame:
    data = read_casdatasets("lossalaefull")
    data["Censored"] = data["Censored"].astype("bool")
    amounts = ["Loss", "ALAE", "Limit"]
    data[amounts] = data[amounts].astype("float64")
    return data


def build_uslapseagent() -> pd.DataFrame:
    """
    Drop DJIA, which was measured at termination and is constant for in-force policies,
    and the termination indicators that duplicate termination.cause.
    """
    data = read_casdatasets("uslapseagent")
    data["issue.date"] = data["issue.date"].dt.date
    data["termination.cause"] = data["termination.cause"].astype("category")
    return data.drop(columns=["DJIA", "surrender", "death", "other", "allcause"])


def build_eusavingulnops() -> pd.DataFrame:
    """
    Drop the economic indicators, which were measured at termination and so reveal the
    outcome, and columns that carry no information.
    """
    data = read_casdatasets("eusavingULnoPS")
    for column in ("issue.date", "termination.date"):
        data[column] = data[column].dt.date
    for column in ("gender", "lapse.reason"):
        data[column] = data[column].astype("category")
    data["underwriting.age"] = data["underwriting.age"].astype("int64")
    measured_at_termination = data.columns[data.columns.str.contains("relvar")]
    return data.drop(columns=[*measured_at_termination, "policy.ID", "premium.frequency"])


def build_deepsurv(path: str, features: list[str]) -> pd.DataFrame:
    """
    Concatenate the train and test parts of a DeepSurv data set.

    The sources have no feature names. The names used here were determined by matching
    the values with the original studies: every patient in METABRIC (cBioPortal, study
    brca_metabric) and GBSG (`rotterdam` and `gbsg` in the R package survival), and every
    uniquely identifiable patient in SUPPORT (support2 from hbiostat.org).
    """
    with h5py.File(download(f"{DEEPSURV}/{path}")) as file:
        parts = [file["train"], file["test"]]
        x, time, event = (
            np.concatenate([part[key][:] for part in parts]) for key in "xte"
        )
    data = pd.DataFrame(x, columns=features)
    return data.assign(time=time, event=event.astype("bool"))


def build_gbsg() -> pd.DataFrame:
    return build_deepsurv(
        "gbsg/gbsg_cancer_train_test.h5",
        [
            "hormone_therapy",
            "tumor_size",
            "postmenopausal",
            "age",
            "positive_nodes",
            "progesterone_receptor",
            "estrogen_receptor",
        ],
    )


def build_metabric() -> pd.DataFrame:
    return build_deepsurv(
        "metabric/metabric_IHC4_clinical_train_test.h5",
        [
            "EGFR",
            "PGR",
            "ERBB2",
            "MKI67",
            "hormone_therapy",
            "radiotherapy",
            "chemotherapy",
            "er_positive",
            "age",
        ],
    )


def build_support() -> pd.DataFrame:
    return build_deepsurv(
        "support/support_train_test.h5",
        [
            "age",
            "male",
            "comorbidities",
            "race",
            "diabetes",
            "dementia",
            "cancer",
            "mean_blood_pressure",
            "heart_rate",
            "respiration_rate",
            "temperature",
            "sodium",
            "white_blood_cell_count",
            "creatinine",
        ],
    )


def build_scikit_survival(
    file: str,
    *,
    time: str,
    event: str,
    event_value: str = "1",
    drop: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Read a file like scikit-survival does, with the columns in alphabetical order."""
    values, attributes = arff.loadarff(download(f"{SCIKIT_SURVIVAL}/{file}.arff"))
    columns = {}
    for name in sorted(attributes.names()):
        kind, categories = attributes[name]
        if kind == "nominal":
            decoded = [value.decode() for value in values[name]]
            # Missing values are a question mark, which is not among the categories.
            known = [value if value != "?" else None for value in decoded]
            columns[name] = pd.Series(pd.Categorical(known, categories=categories))
        else:
            columns[name] = pd.Series(values[name])

    data = pd.DataFrame(columns)
    outcome = {"time": data.pop(time), "event": data.pop(event) == event_value}
    return data.drop(columns=list(drop)).assign(**outcome)


def build_nhanes() -> pd.DataFrame:
    """The sign of the label tells whether the subject died."""
    data, labels = (
        pd.read_csv(download(f"{SHAP}/NHANESI_{part}.csv"), index_col=0) for part in "Xy"
    )
    label = labels["y"]
    if not data.index.equals(label.index):
        raise RuntimeError("NHANES features and labels do not belong together")
    return data.assign(time=label.abs(), event=label > 0).reset_index(drop=True)


BUILDERS: dict[str, Callable[[], pd.DataFrame]] = {
    "aids": lambda: build_scikit_survival(
        "actg320", time="time", event="censor", drop=("time_d", "censor_d")
    ),
    "breast_cancer": lambda: build_scikit_survival(
        "breast_cancer_GSE7390-metastasis", time="t.tdm", event="e.tdm"
    ),
    "eusavingulnops": build_eusavingulnops,
    # The cause of death, chapter, reveals the outcome.
    "flchain": lambda: build_scikit_survival(
        "flchain", time="futime", event="death", event_value="dead", drop=("chapter",)
    ),
    "freclaimset3dam9207": lambda: build_claim_settlements("freclaimset3dam9207"),
    "freclaimset3fire9207": lambda: build_claim_settlements("freclaimset3fire9207"),
    "gbsg": build_gbsg,
    "gbsg2": lambda: build_scikit_survival("GBSG2", time="time", event="cens"),
    "lossalaefull": build_lossalaefull,
    "metabric": build_metabric,
    "nhanes": build_nhanes,
    "support": build_support,
    "uslapseagent": build_uslapseagent,
    "veterans": lambda: build_scikit_survival(
        "veteran", time="Survival_in_days", event="Status", event_value="dead"
    ),
    "whas500": lambda: build_scikit_survival("whas500", time="lenfol", event="fstat"),
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, build in BUILDERS.items():
        data = build()
        path = OUTPUT / f"{name}.parquet"
        data.to_parquet(path, index=False, compression="zstd", compression_level=19)
        print(f"{path.relative_to(ROOT)}: {data.shape}, {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
