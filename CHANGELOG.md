# Changelog

## Unreleased

### Fixed

- `freclaimset3fire9207_duration` returned durations that were too short for 18% of the
  claims, because an early payment was used instead of the last one. **Results based on this
  data set in versions 0.2.1 to 0.2.3 should be recomputed.**
- Open claims in `freclaimset3fire9207_duration` are all censored at the end of 2007, when
  they were last observed. This used to be the time of a payment for most of them.
- `flchain` no longer includes `chapter`, the cause of death, which reveals the outcome.
- `seer` can be loaded with pandas 3.
- All data sets can be loaded on Python 3.11.
- Builds made from a source archive, without git, no longer lack data files.

### Added

- Data sets `breast_cancer`, `eusavingulnops`, `freclaimset3dam9207_duration`,
  `freclaimset3dam9207_height`, `gbsg` and `uslapseagent`.
- `dataset_info` describes a data set: its outcome, size, source, license, features and
  things to be aware of.
- `load_dataset` passes options on to the loading function.
- `survdata.__version__`, and type annotations that are visible to type checkers.

### Changed

- The features of `metabric` and `support` have names instead of `x0`, `x1`, etc. Their
  order is the same.
- In `seer`, text columns are categorical, and names and values are no longer padded with
  spaces: `"T Stage "` is now `"T Stage"`.
- `time` is always a 64-bit float. It was an unsigned 8-bit integer in
  `freclaimset3fire9207_duration`, for which subtraction can overflow.
- The index of `X` always counts from zero.
- `nhanes` is included in the package instead of downloaded.
- Importing the package is faster, and `shap` and `rdata` are no longer dependencies.
- The license metadata covers the included data, part of which has the GPL.

## 0.2.3 and earlier

See the [commit history](https://github.com/vandenheuvel/survival-datasets/commits/v0.2.3).
