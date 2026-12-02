# How to reproduce the results

Everything below uses the archived code. Nothing here runs the locked test: **never run
`step6_locked_test.py --final` again.**

## 0. Environment

Python and package versions used are in `results/environment.txt`. In a fresh Colab or local environment:

```
git clone https://github.com/msubasree2007-eng/AMR-forecasting
cd AMR-forecasting
pip install -r requirements.txt
```

Check the code is the frozen version:

```
sha256sum "analysis and forecasting scripts/amr_core.py"          # starts 229157d37b43
sha256sum "analysis and forecasting scripts/step6_locked_test.py" # starts 5ebb38e44084
```

## 1. Check the saved results (no raw data, seconds)

```
python verify_reproduction.py
```

Expected: `34/34 checks passed`. It re-scores `results/locked_*.csv` and `results/dryrun_*.csv` and compares the
manuscript numbers (for example gradient boosting 1.024 on the locked test and 1.083 on the validation years).

## 2. Re-run the validation analyses from the raw data

Get the raw files as described in `DATA.md`, check their checksums, then:

```
python verify_reproduction.py --rerun-validation ECDC_surveillance_data_Antimicrobial_resistance__1_.csv \
       --esac ESAC_Net_consumption_clean_v2.csv
```

Expected: `50/50 checks passed` (34 from step 1 plus 16 re-run checks). This copies the scripts to a temporary folder, runs `step3b_strict_origin.py`, `step6_locked_test.py --dry-run`
(validation years 2019-2021 only; data after 2021 are never loaded) and optionally `step4_consumption_test.py`,
and compares the tables with the archived logs (tolerance 0.0005 on macro ratios).

To run individual steps, in this order, from the folder with the scripts:

| Step | Command | Archived output | Manuscript content |
|---|---|---|---|
| 2 | `python step2_eda.py CSV` | `results/step2.log` | exploratory analysis, 2005-2018 |
| 3 | `python step3_gate.py CSV` | `results/step3_gate.log` | original-evaluation gate |
| 3b | `python step3b_strict_origin.py CSV` | `results/step3b_validation_results.txt` | strict validation results |
| 3c | `python step3c_robustness.py CSV` | `results/step3c_robustness.log` | robustness checks |
| 3d | `python step3d_nearzero.py CSV` | `results/step3d_nearzero.log` | E. coli carbapenems sensitivity |
| 4 | `python step4_consumption_test.py CSV ESAC.csv` | `results/step4_consumption_primary.log` | H4 (validation years) |
| 5 | `python step5_intervals.py CSV` | `results/step5_intervals.log` | H5 on validation years |
| 6 | `python step6_locked_test.py --dry-run CSV` | `results/step6_dryrun.log` | dry run of the locked-test code on validation years |
| 7 | `python step7_added_metrics.py validation CSV` | not archived yet | exploratory checks (validation) |
| 7 | `python step7_added_metrics.py csv results/locked_point_forecasts.csv` | not archived yet | the same checks on the saved locked forecasts |

`CSV` is the ECDC export. Random seeds are fixed in the code. Differences in the third decimal can occur with other
package versions (see `requirements.txt`).

## 3. The locked test

The locked-test results are in `results/locked_*.csv` and `results/step6_locked_test_results.txt`. They are checked by
step 1 above. `LOCKED_TEST_DONE.txt` records the code hashes. The execution history is in `README.md`.

## 4. Genomic case study (H3)

<<FILL: command(s) to reproduce H3, once the script and the derived panel are uploaded; see DATA.md section 3>>
