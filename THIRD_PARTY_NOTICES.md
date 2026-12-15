# Third-party data

The code in this package has the MIT license, see `LICENSE`. It is distributed together with
the data sets below, which have their own licenses. All of them were converted to another
file format, except for `seer.csv`. Any other changes are listed. The conversion is done by
[`scripts/build_data.py`](https://github.com/vandenheuvel/survival-datasets/blob/main/scripts/build_data.py),
which also has the exact location of each source.

## CASdatasets: GPL-2.0-or-later

Files: `eusavingulnops.parquet`, `freclaimset3dam9207.parquet`,
`freclaimset3fire9207.parquet`, `lossalaefull.parquet`, `uslapseagent.parquet`

From the R package [CASdatasets](https://github.com/dutangc/CASdatasets) by Christophe Dutang
and Arthur Charpentier, with contributions by Ewen Gallic and Julien Siharath. The license is
in `LICENSES/GPL-2.0-or-later.txt`.

Changes: columns were removed that reveal the outcome, are constant, identify a row, or are
not used by this package.

Please cite: C. Dutang and A. Charpentier (2024), CASdatasets: Insurance datasets, R package
version 1.2-0.

## SEER Breast Cancer Data: CC-BY-4.0

File: `seer.csv`

Jing Teng (2019), SEER Breast Cancer Data, IEEE Dataport,
<https://doi.org/10.21227/a9qy-ph35>. Based on the November 2017 update of the SEER Program of
the National Cancer Institute. The license is in `LICENSES/CC-BY-4.0.txt`.

The file was obtained from
[a copy on Kaggle](https://web.archive.org/web/20260108190848/https://www.kaggle.com/code/jnegrini/breast-cancer-dataset).
It was attributed to the source above because its contents match the description there.

## DeepSurv: MIT

Files: `gbsg.parquet`, `metabric.parquet`, `support.parquet`

From [DeepSurv](https://github.com/jaredleekatzman/DeepSurv), Copyright (c) 2016 Jared
Katzman. The terms are those of the MIT license in `LICENSE`.

Changes: the training and test parts were combined, and the features were given names.

Please cite: J. L. Katzman et al. (2018), DeepSurv: personalized treatment recommender system
using a Cox proportional hazards deep neural network, BMC Medical Research Methodology 18,
<https://doi.org/10.1186/s12874-018-0482-1>.

## shap: MIT

File: `nhanes.parquet`

From [shap](https://github.com/shap/shap), Copyright (c) 2018 Scott Lundberg. The terms are
those of the MIT license in `LICENSE`. The underlying data is from the first National Health
and Nutrition Examination Survey of the US National Center for Health Statistics.

Changes: the label was split into a time and an event indicator.

# Data from scikit-survival

The data sets `aids`, `breast_cancer`, `flchain`, `gbsg2`, `veterans` and `whas500` are not
distributed with this package. They are loaded from
[scikit-survival](https://github.com/sebp/scikit-survival), which has the GPL-3.0-or-later
license.
