# Forecasting national antimicrobial resistance from ECDC EARS-Net data

Code, saved forecasts and logs for the manuscript *"Forecasting national antimicrobial resistance: a strictly
time-ordered benchmark against persistence in European surveillance data"* (Subasree M).

- Archive (Zenodo): https://doi.org/10.5281/zenodo.24740795
- Repository: https://github.com/msubasree2007-eng/AMR-forecasting
- Licence: MIT (code). Citation: see `CITATION.cff`.

## What this repository does

Strict real-time evaluation of persistence, drift, damped drift, simple exponential smoothing (SES), Elastic Net
and gradient boosting for national resistance forecasts (horizons 1-5 years), a pre-specified gate, a locked test on
2022-2024, a consumption case study (H4), a genomic case study (H3) and split-conformal prediction intervals (H5).

Splits: training 2005-2018, validation 2019-2021, locked test 2022-2024. A model forecasting from origin O uses
only outcomes with target year <= O.

## Quick check without any raw data (seconds)

```
pip install -r requirements.txt
python verify_reproduction.py
```

This re-scores the saved forecasts in `results/` with the archived code and prints every reported number next to the
re-computed one (PASS/FAIL). To re-run the validation analyses from the raw ECDC file, see `REPRODUCE.md`.

## Folder structure

```
verify_reproduction.py            reported vs re-computed numbers (never runs the locked test)
DATA.md                           data sources, download steps, file checksums, cleaning rules
REPRODUCE.md                      step-by-step instructions, expected outputs, order of scripts
requirements.txt                  pinned package versions (Python version in results/environment.txt)
analysis and forecasting scripts/
  amr_core.py                     shared functions (data preparation, models, evaluation, conformal)
  step2_eda.py                    exploratory analysis (2005-2018 only)
  step3_gate.py                   gate on the original (non-strict) evaluation
  step3b_strict_origin.py         strict real-time evaluation on the validation years
  step3c_robustness.py            robustness checks
  step3d_nearzero.py              sensitivity to the E. coli carbapenems series
  step4_consumption_test.py       H4: antibiotic consumption features (validation years only)
  step5_intervals.py              H5: conformal intervals (validation years)
  step6_locked_test.py            --dry-run (validation years) and the locked test (--final)
  step7_added_metrics.py          exploratory checks added after the locked test (RMSE, MASE, horizons, clustering)
results/
  LOCKED_TEST_DONE.txt            marker written by step6 --final (code hashes, date)
  locked_*.csv, step6_locked_test_results.txt    locked-test forecasts, intervals and printed results
  dryrun_*.csv, step6_dryrun.log                 the same analysis on the validation years
  step3b_*, step3c_*, step3d_*, step4_*, step5_*.log   logs of the validation analyses
  step2.log, step2_outputs/       exploratory outputs
  environment.txt                 Python and package versions used
```

## Data

Raw data are not redistributed here; `DATA.md` gives the source, the download steps, the expected file contents and
checksums for each input.

## Locked test: execution history

`step6_locked_test.py --final` was intended as a single evaluation but was executed more than once (on or about
31 Oct, 4 Nov and 9 Nov 2026). Google Colab sessions are ephemeral, so the guard file `LOCKED_TEST_DONE.txt` did not
persist between sessions. The outputs of the runs compared were identical, and no model or setting changed between
runs. The reported numbers come from the files in `results/`. Do not run `--final` again.

## Integrity check

```
sha256sum "analysis and forecasting scripts/amr_core.py"         # begins 229157d37b43
sha256sum "analysis and forecasting scripts/step6_locked_test.py" # begins 5ebb38e44084
```

## Scope notes

- H4 (consumption) was evaluated on the validation years 2019-2021 only and was not repeated on the locked test.
- `step7_added_metrics.py` ran after the locked test and is exploratory. Its `csv` mode only re-scores saved forecasts.
- The genomic case study (H3) script and derived panel are listed in `DATA.md` section 3 (<<FILL: upload `h3_build_panel.py` and the panel file, then delete this note>>).

## Software

Python and package versions are in `results/environment.txt` and `requirements.txt`.

## Licence and citation

Code: MIT (see `LICENSE`). If you use this work, cite the Zenodo archive (see `CITATION.cff`).
