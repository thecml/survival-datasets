"""
Functions to load each of the data sets.

Every function returns the features `X` as a data frame, and the outcomes `y` as a
structured array with the fields `event` (bool, false if censored) and `time` (float).
"""

from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ._registry import SurvivalData, register

_CASDATASETS = "GPL-2.0-or-later (CASdatasets)"
_DEEPSURV = "MIT (DeepSurv)"
_SKSURV = "Provided by scikit-survival"

_LAST_CLAIMS_YEAR = 2007


def convert_to_structured(
    time: npt.ArrayLike, event: npt.ArrayLike, time_format: str = "f8"
) -> npt.NDArray[Any]:
    """Combine times and event indicators in a structured array."""
    time, event = np.asarray(time), np.asarray(event)
    if time.shape != event.shape or time.ndim != 1:
        raise ValueError(
            "time and event should be one-dimensional and equally long, "
            f"got shapes {time.shape} and {event.shape}"
        )

    y = np.empty(len(time), dtype=[("event", "bool"), ("time", time_format)])
    y["event"] = event
    y["time"] = time
    return y


def _read_parquet(name: str) -> pd.DataFrame:
    path = resources.files("survdata").joinpath("data", f"{name}.parquet")
    with path.open("rb") as file:
        return pd.read_parquet(file)


def _load_bundled(name: str) -> SurvivalData:
    X = _read_parquet(name)
    y = convert_to_structured(X.pop("time"), X.pop("event"))
    return X, y


def _load_from_sksurv(loader: str, *, time: str, event: str) -> SurvivalData:
    # Importing scikit-survival is slow, so only do it when it is needed.
    from sksurv import datasets as sksurv_datasets

    X, y = getattr(sksurv_datasets, loader)()
    return X, convert_to_structured(y[time], y[event])


def _is_event(cause: pd.Series, event: str, causes: dict[str, str]) -> pd.Series:
    """Whether a policy ended by the requested event; `causes` maps options to values."""
    if event == "any":
        return cause.isin(list(causes.values()))
    if event not in causes:
        raise ValueError(f"Unknown event {event}, choose one of any, {', '.join(causes)}")
    return cause.eq(causes[event])


def _settlement_duration(
    paid: npt.NDArray[np.floating],
    occurrence_year: npt.NDArray[np.integer],
    finalized: npt.NDArray[np.bool_],
) -> npt.NDArray[Any]:
    """
    Years from occurrence until the last payment, or until the end of observation.

    Columns of `paid` hold the cumulative amount paid at the end of consecutive years, the
    last one being 2007. Claims that are not finalized are censored in that year, because
    that is when they were last known to be open.
    """
    paid_in_year = np.diff(paid, axis=1, prepend=0.0) > 0
    years_since_payment = paid_in_year[:, ::-1].argmax(axis=1)
    end_year = np.where(
        finalized, _LAST_CLAIMS_YEAR - years_since_payment, _LAST_CLAIMS_YEAR
    )
    duration: npt.NDArray[Any] = end_year - occurrence_year
    return duration


def _load_claim_settlements(name: str, outcome: str) -> SurvivalData:
    X = _read_parquet(name)
    last_estimate = X.pop("inc_Y0")
    paid_columns = [f"paid_Y{years_ago}" for years_ago in range(15, -1, -1)]
    paid = X[paid_columns]
    X = X.drop(columns=paid_columns)
    total_paid = paid["paid_Y0"]
    # A claim is considered finalized if everything that was expected has been paid.
    finalized = (total_paid - last_estimate).abs() < 1e-3

    if outcome == "height":
        return X, convert_to_structured(total_paid, finalized)

    occurrence_year = pd.to_datetime(X["OccurDate"]).dt.year
    duration = _settlement_duration(
        paid.to_numpy(), occurrence_year.to_numpy(), finalized.to_numpy()
    )
    return X, convert_to_structured(duration, finalized)


_CLAIM_FEATURES = {
    "NbEmployee": "Number of employees of the insured company",
    "NbSite": "Number of sites of the insured company",
    "Surface": "Insured surface",
    "RiskCateg": "Risk category with unknown meaning",
    "OccurDate": "Date on which the damage occurred",
}
_CLAIMS_SOURCE = "https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html"
_CLAIM_DURATION = {
    "time": "Years from occurrence to last payment",
    "event": "Claim is fully paid",
    "source": _CLAIMS_SOURCE,
    "license": _CASDATASETS,
    "features": _CLAIM_FEATURES,
    "notes": (
        "A claim is considered fully paid if the amount paid equals the last estimate.",
        "Open claims are censored at the end of 2007, the last year in the data.",
        "Many times are zero, as payments are only known per calendar year.",
    ),
}
_CLAIM_HEIGHT = {
    "time": "Amount paid (EUR)",
    "event": "Claim is fully paid",
    "source": _CLAIMS_SOURCE,
    "license": _CASDATASETS,
    "features": _CLAIM_FEATURES,
    "notes": (
        "A claim is considered fully paid if the amount paid equals the last estimate.",
        "Some times are zero: open claims for which nothing has been paid yet.",
    ),
}


@register(
    "aids",
    title="HIV-infected patients in a clinical trial (ACTG 320)",
    time="Days to AIDS or death",
    event="AIDS-defining event or death",
    n_samples=1151,
    n_features=11,
    n_events=96,
    source="https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/",
    license=_SKSURV,
)
def load_aids_dataset() -> SurvivalData:
    """
    Load the AIDS Clinical Trial data set.

    https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/
    """
    return _load_from_sksurv("load_aids", time="time", event="censor")


@register(
    "breast_cancer",
    title="Node-negative breast cancer patients with gene expressions (TRANSBIG)",
    time="Days to distant metastasis",
    event="Distant metastasis",
    n_samples=198,
    n_features=80,
    n_events=51,
    source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390",
    license=_SKSURV,
    features={
        "X...": "Expression of a gene, named after its Affymetrix probe set",
        "er": "Estrogen receptor status",
    },
)
def load_breast_cancer_dataset() -> SurvivalData:
    """
    Load the TRANSBIG breast cancer data set, with the 76 genes of a prognostic signature.

    Primary source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE7390
    """
    return _load_from_sksurv("load_breast_cancer", time="t.tdm", event="e.tdm")


@register(
    "eusavingulnops",
    title="Unit-linked saving policies of a European life insurer",
    time="Days from issue to termination",
    event="Policy ended, by surrender or by a claim",
    n_samples=21921,
    n_features=6,
    n_events=8041,
    source="https://dutangc.github.io/CASdatasets/reference/eusavingsurrender.html",
    license=_CASDATASETS,
    notes=(
        "Use the option `event` to study one cause: `surrender` or `claim`. Policies "
        "that ended for another cause are then censored.",
        "The economic indicators in the original data are left out. They were measured "
        "at termination, so they reveal the outcome.",
    ),
)
def load_eusavingulnops_dataset(event: str = "any") -> SurvivalData:
    """
    Load unit-linked saving policies without profit sharing, observed from 1999 to 2008.

    Policies in force are censored at the start of 2008.

    https://dutangc.github.io/CASdatasets/reference/eusavingsurrender.html

    Args:
        event: The cause of termination to study, `surrender` or `claim`. Policies that
            ended for another cause are censored. By default, any termination counts.
    """
    X = _read_parquet("eusavingulnops")
    end = pd.to_datetime(X.pop("termination.date"))
    days = (end - pd.to_datetime(X["issue.date"])).dt.days
    causes = {"surrender": "Surrender", "claim": "Claim"}
    return X, convert_to_structured(days, _is_event(X.pop("lapse.reason"), event, causes))


@register(
    "flchain",
    title="Residents of Olmsted County with a free light chain assay",
    time="Days to death",
    event="Death",
    n_samples=7874,
    n_features=8,
    n_events=2169,
    source="https://doi.org/10.1016/j.mayocp.2012.03.009",
    license=_SKSURV,
    features={
        "sample.yr": "Year in which the blood sample was taken",
        "kappa": "Serum free light chain, kappa portion",
        "lambda": "Serum free light chain, lambda portion",
        "flc.grp": "Free light chain group, as used in the original analysis",
        "mgus": "Diagnosed with monoclonal gammapathy",
    },
    notes=(
        "`creatinine` has missing values.",
        "The cause of death, `chapter`, is left out, as it reveals the outcome.",
        "Three times are zero.",
    ),
)
def load_flchain_dataset() -> SurvivalData:
    """
    Load the assay of serum free light chain for 7874 subjects.

    The cause of death (`chapter`) is left out, as it is only known for those who died.

    Primary source: https://doi.org/10.1016/j.mayocp.2012.03.009
    """
    X, y = _load_from_sksurv("load_flchain", time="futime", event="death")
    return X.drop(columns="chapter"), y


@register(
    "freclaimset3dam9207_duration",
    title="Damage claims of a French commercial insurer, time to settle",
    n_samples=109992,
    n_features=5,
    n_events=105074,
    **_CLAIM_DURATION,
)
def load_freclaimset3dam9207_duration() -> SurvivalData:
    """
    Load how many years it took to settle damage claims that occurred in 1992-2007.

    Claims that are still open are censored at the end of 2007.

    https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    return _load_claim_settlements("freclaimset3dam9207", "duration")


@register(
    "freclaimset3dam9207_height",
    title="Damage claims of a French commercial insurer, amount paid",
    n_samples=109992,
    n_features=5,
    n_events=105074,
    **_CLAIM_HEIGHT,
)
def load_freclaimset3dam9207_height() -> SurvivalData:
    """
    Load how much was paid for damage claims that occurred in 1992-2007.

    Claims that are still open are censored at the amount paid up to the end of 2007.

    https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    return _load_claim_settlements("freclaimset3dam9207", "height")


@register(
    "freclaimset3fire9207_duration",
    title="Fire claims of a French commercial insurer, time to settle",
    n_samples=58056,
    n_features=5,
    n_events=53780,
    **_CLAIM_DURATION,
)
def load_freclaimset3fire9207_duration() -> SurvivalData:
    """
    Load how many years it took to settle fire claims that occurred in 1992-2007.

    Claims that are still open are censored at the end of 2007.

    https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    return _load_claim_settlements("freclaimset3fire9207", "duration")


@register(
    "freclaimset3fire9207_height",
    title="Fire claims of a French commercial insurer, amount paid",
    n_samples=58056,
    n_features=5,
    n_events=53780,
    **_CLAIM_HEIGHT,
)
def load_freclaimset3fire9207_height() -> SurvivalData:
    """
    Load how much was paid for fire claims that occurred in 1992-2007.

    Claims that are still open are censored at the amount paid up to the end of 2007.

    https://dutangc.github.io/CASdatasets/reference/freclaimset9207.html
    """
    return _load_claim_settlements("freclaimset3fire9207", "height")


@register(
    "gbsg",
    title="Breast cancer patients of the Rotterdam tumor bank and the GBSG 2 trial",
    time="Months to recurrence or death",
    event="Recurrence or death",
    n_samples=2232,
    n_features=7,
    n_events=1267,
    source="https://doi.org/10.1186/s12874-018-0482-1",
    license=_DEEPSURV,
    features={
        "tumor_size": "0: at most 20 mm, 1: 20-50 mm, 2: more than 50 mm",
        "progesterone_receptor": "Progesterone receptors (fmol/l)",
        "estrogen_receptor": "Estrogen receptors (fmol/l)",
    },
    notes=(
        "The first 1546 rows are the Rotterdam patients, on which DeepSurv was trained. "
        "The last 686 are the GBSG 2 patients, also available as `gbsg2`.",
    ),
)
def load_gbsg_dataset() -> SurvivalData:
    """
    Load the combined Rotterdam and German Breast Cancer Study Group data.

    As prepared for the DeepSurv paper: https://doi.org/10.1186/s12874-018-0482-1
    """
    return _load_bundled("gbsg")


@register(
    "gbsg2",
    title="Breast cancer patients of the GBSG 2 trial",
    time="Days to recurrence or death",
    event="Recurrence or death",
    n_samples=686,
    n_features=8,
    n_events=299,
    source="https://doi.org/10.1200/JCO.1994.12.10.2086",
    license=_SKSURV,
    features={
        "horTh": "Received hormonal therapy",
        "menostat": "Menopausal status",
        "pnodes": "Number of positive nodes",
        "progrec": "Progesterone receptors (fmol/l)",
        "estrec": "Estrogen receptors (fmol/l)",
        "tgrade": "Tumor grade",
        "tsize": "Tumor size (mm)",
    },
)
def load_gbsg2_dataset() -> SurvivalData:
    """
    Load the German Breast Cancer Study Group 2 data set.

    Primary source: https://doi.org/10.1200/JCO.1994.12.10.2086
    """
    return _load_from_sksurv("load_gbsg2", time="time", event="cens")


@register(
    "lossalaefull",
    title="General liability insurance claims",
    time="Indemnity payment (USD)",
    event="Payment is not capped by the policy limit",
    n_samples=1500,
    n_features=2,
    n_events=1466,
    source="https://doi.org/10.1080/10920277.1998.10595749",
    license=_CASDATASETS,
    features={
        "ALAE": "Allocated loss adjustment expense (USD), such as lawyers' fees",
        "Limit": "Policy limit (USD), missing if there is none",
    },
)
def load_lossalaefull_dataset() -> SurvivalData:
    """
    Load claims with an indemnity payment and an allocated loss adjustment expense.

    Primary source: Frees, E. W. and Valdez, E. A. (1998) Understanding relationships
    using copulas. North American Actuarial Journal, 2, 1-15,
    https://doi.org/10.1080/10920277.1998.10595749
    """
    X = _read_parquet("lossalaefull")
    return X, convert_to_structured(X.pop("Loss"), ~X.pop("Censored"))


@register(
    "metabric",
    title="Breast cancer patients with gene expressions (METABRIC)",
    time="Months to death",
    event="Death",
    n_samples=1904,
    n_features=9,
    n_events=1103,
    source="https://doi.org/10.1186/s12874-018-0482-1",
    license=_DEEPSURV,
    features={
        "EGFR": "Expression of this gene, log intensity",
        "PGR": "Expression of this gene, log intensity",
        "ERBB2": "Expression of this gene, log intensity",
        "MKI67": "Expression of this gene, log intensity",
        "er_positive": "Estrogen receptor positive by immunohistochemistry; "
        "0 if unknown, for 30 patients",
    },
    notes=("One time is zero.",),
)
def load_metabric_dataset() -> SurvivalData:
    """
    Load data of the Molecular Taxonomy of Breast Cancer International Consortium.

    As prepared for the DeepSurv paper: https://doi.org/10.1186/s12874-018-0482-1
    """
    X, y = _load_bundled("metabric")
    genes = ["EGFR", "PGR", "ERBB2", "MKI67"]
    treatments = ["hormone_therapy", "radiotherapy", "chemotherapy"]
    return X[[*genes, "age", *treatments, "er_positive"]], y


@register(
    "nhanes",
    title="Participants in a US health survey (NHANES I)",
    time="Years to death",
    event="Death",
    n_samples=14264,
    n_features=79,
    n_events=4711,
    source="https://web.archive.org/web/20260108183811/https://shap.readthedocs.io/en/latest/generated/shap.datasets.nhanesi.html",
    license="MIT (shap)",
    notes=("Many laboratory measurements have missing values.",),
)
def load_nhanes_dataset() -> SurvivalData:
    """
    Load NHANES I data with survival times, as prepared for the shap package.

    https://web.archive.org/web/20260108183811/https://shap.readthedocs.io/en/latest/generated/shap.datasets.nhanesi.html
    """
    return _load_bundled("nhanes")


@register(
    "seer",
    title="Breast cancer patients in US cancer registries (SEER)",
    time="Months to death",
    event="Death",
    n_samples=4024,
    n_features=14,
    n_events=616,
    source="https://doi.org/10.21227/a9qy-ph35",
    license="CC-BY-4.0",
    features={
        "6th Stage": "Stage according to the sixth edition of the AJCC manual",
        "differentiate": "Tumor differentiation, equivalent to `Grade`",
        "A Stage": "Whether the tumor has spread regionally or to distant parts",
        "Tumor Size": "Tumor size (mm)",
        "Reginol Node Positive": "Positive regional nodes (spelled as in the source)",
    },
)
def load_seer_dataset() -> SurvivalData:
    """
    Load breast cancer patients from the November 2017 update of the SEER Program.

    Teng, J. (2019) SEER Breast Cancer Data, https://doi.org/10.21227/a9qy-ph35
    """
    path = resources.files("survdata").joinpath("data", "seer.csv")
    with path.open("rb") as file:
        X = pd.read_csv(file)

    # Some names and values in the source are padded with spaces.
    X.columns = X.columns.str.strip()
    y = convert_to_structured(X.pop("Survival Months"), X.pop("Status").eq("Dead"))
    for column in X.select_dtypes(exclude="number"):
        X[column] = X[column].str.strip().astype("category")
    return X, y


@register(
    "support",
    title="Seriously ill hospitalized adults (SUPPORT)",
    time="Days to death",
    event="Death",
    n_samples=8873,
    n_features=14,
    n_events=6036,
    source="https://doi.org/10.1186/s12874-018-0482-1",
    license=_DEEPSURV,
    features={
        "comorbidities": "Number of comorbidities",
        "race": "0: other, 1: white, 2: black, 3: hispanic, 4: asian, 5: unknown",
        "cancer": "0: metastatic, 1: no, 2: yes",
        "mean_blood_pressure": "Mean arterial blood pressure (mmHg)",
        "temperature": "Body temperature (degrees Celsius)",
        "sodium": "Serum sodium (mEq/l)",
        "white_blood_cell_count": "White blood cells (thousands per cubic mm)",
        "creatinine": "Serum creatinine (mg/dl)",
    },
    notes=("`race` and `cancer` are unordered codes, not quantities.",),
)
def load_support_dataset() -> SurvivalData:
    """
    Load the Study to Understand Prognoses Preferences Outcomes and Risks of Treatment.

    As prepared for the DeepSurv paper: https://doi.org/10.1186/s12874-018-0482-1
    """
    return _load_bundled("support")


@register(
    "uslapseagent",
    title="Whole life policies of a US insurer",
    time="Quarters from issue to termination",
    event="Policy ended, by surrender, death or another cause",
    n_samples=29317,
    n_features=8,
    n_events=14864,
    source="https://doi.org/10.1007/s13385-018-0165-7",
    license=_CASDATASETS,
    features={
        "acc.death.rider": "Whether the policy covers accidental death",
        "annual.premium": "Annual premium, standardized",
    },
    notes=(
        "Use the option `event` to study one cause: `surrender`, `death` or `other`. "
        "Policies that ended for another cause are then censored.",
        "The Dow Jones index in the original data is left out. It was measured at "
        "termination, so it reveals the outcome.",
    ),
)
def load_uslapseagent_dataset(event: str = "any") -> SurvivalData:
    """
    Load whole life policies sold by tied agents from 1995.

    Primary source: Milhaud, X. and Dutang, C. (2018) Lapse tables for lapse risk
    management in insurance: a competing risk approach. European Actuarial Journal, 8,
    97-126, https://doi.org/10.1007/s13385-018-0165-7

    Args:
        event: The cause of termination to study, `surrender`, `death` or `other`.
            Policies that ended for another cause are censored. By default, any
            termination counts.
    """
    X = _read_parquet("uslapseagent")
    causes = {cause: cause for cause in ("surrender", "death", "other")}
    ended = _is_event(X.pop("termination.cause"), event, causes)
    return X, convert_to_structured(X.pop("duration"), ended)


@register(
    "veterans",
    title="Veterans with lung cancer in a clinical trial",
    time="Days to death",
    event="Death",
    n_samples=137,
    n_features=6,
    n_events=128,
    source="https://doi.org/10.1002/9781118032985",
    license=_SKSURV,
)
def load_veterans_dataset() -> SurvivalData:
    """
    Load data from the Veterans' Administration Lung Cancer Trial.

    Primary source: Kalbfleisch, J. D. and Prentice, R. L. (2002) The Statistical Analysis
    of Failure Time Data, https://doi.org/10.1002/9781118032985
    """
    return _load_from_sksurv(
        "load_veterans_lung_cancer", time="Survival_in_days", event="Status"
    )


@register(
    "whas500",
    title="Patients with a heart attack (Worcester Heart Attack Study)",
    time="Days to death",
    event="Death",
    n_samples=500,
    n_features=14,
    n_events=215,
    source="https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/",
    license=_SKSURV,
    features={
        "afb": "Atrial fibrillation",
        "av3": "Complete heart block",
        "chf": "Congestive heart complications",
        "cvd": "History of cardiovascular disease",
        "diasbp": "Initial diastolic blood pressure (mmHg)",
        "hr": "Initial heart rate (beats per minute)",
        "los": "Length of hospital stay (days)",
        "miord": "Order of the heart attack: 0: first, 1: recurrent",
        "mitype": "Type of the heart attack: 0: non Q-wave, 1: Q-wave",
        "sho": "Cardiogenic shock",
        "sysbp": "Initial systolic blood pressure (mmHg)",
    },
    notes=(
        "`los` is only known at discharge. It equals the time to death for the 40 "
        "patients who died in hospital.",
    ),
)
def load_whas500_dataset() -> SurvivalData:
    """
    Load the Worcester Heart Attack Study data set.

    https://web.archive.org/web/20170114043458/http://www.umass.edu/statdata/statdata/data/
    """
    return _load_from_sksurv("load_whas500", time="lenfol", event="fstat")
