# Design-based temporal validation of a proficiency-risk model across PISA cycles

Code and stored results for the article *Design-based temporal validation of a proficiency-risk model across PISA cycles: equivalence testing and unlabelled prevalence adjustment from 2022 to 2025 in Indonesia*.

The study trains a cumulative ordinal LightGBM model on the Indonesian PISA 2022 sample (13,439 students in 410 schools) with five-fold school-grouped cross-fitting and applies the five fold models to the Indonesian PISA 2025 sample (14,168 students in 419 schools). Malaysia, Thailand, the Philippines and Brunei Darussalam serve as descriptive replications. Every contrast combines the 10 plausible values (PVs), the 80 Fay BRR replicate weights of each cycle and the link error between the cycles. RQ1 tests whether the change in quadratic weighted kappa (QWK) lies within ±0.08; RQ2 estimates the error of the predicted 2025 share below Level 2 without adjustment, after covariate-shift weighting, after EM prior adjustment, after recalibration on 30% of the 2025 schools, and for an oracle. The analysis plan was registered on OSF before the 2025 plausible values were read; the registration hashes of the code and data products are in `06_results/tables/s6_02/p2_registration_hashes.csv`, and the time at which the 2025 plausible values were first opened is in `06_results/tables/s6_03/p2_s6_04_pv25/unblinding_record.json`.

## Contents

| Folder | What it holds |
|---|---|
| `05_code/server/` | Scripts that produced the registered and post hoc results on the analysis server, in the exact versions used (each file carries a `VERSION_TAG`), and the shell drivers that ran them in parallel |
| `05_code/*.py` | Scripts that read only the stored results: recomputation of the pooled estimates and tests, post hoc tables, figures |
| `06_results/tables/` | Stored outputs of every step (see below) |
| `figures/` | Figures of the article; `fig01_protocol.mmd` is the source of Figure S1 |
| `run_all.sh` | Runs all steps in order |

The PISA 2022 and PISA 2025 data are not included. The public-use files are available from the OECD website without registration. No student-level data, fitted models or predictions are included.

### Stored results

| Folder | Step |
|---|---|
| `s5_audit/` | Design by system and cycle, comparability audit of the common variables, precision of the equivalence margins |
| `s6_01/<CNT>/` | Feature lists, label summaries, hashed school fold assignments (`p2_folds_outer_*.csv`, `p2_folds_inner_*.csv`) and SHA-256 hashes of every data product |
| `s6_02/` | Registration hashes; per system, variant and fold: tuning results, selected hyperparameters, timing, versions; 2022 out-of-fold metrics and model manifests |
| `s6_02_timing/` | Timing run used to size the jobs |
| `s6_03/p2_s6_03/fake_identity/`, `fake_insample/` | Checks with known answers, run before the 2025 plausible values were read |
| `s6_03/p2_s6_03/shift_test/` | Artificial shift test inside PISA 2022, run before the 2025 plausible values were read |
| `s6_03/p2_s6_03/real/` | The 16 registered runs: `thetas_<run>.npz` holds every metric for every PV and weight (array of 10 PVs × 81 weights, full sample first; condition d adds 50 label draws), `rq1_*.csv`, `rq2_*.csv`, `rq2_h2_tost_*.csv` the pooled estimates and tests, `summary_all_runs.csv` an overview |
| `s6_03/p2_s6_04_pv25/` | Unblinding record |
| `s6_05/` | Runtimes, model complexity, package versions, script hashes, data behind the figures |
| `s8_rev1/` | Post hoc analyses: persistence baseline, smallest margin (local); direct and difference estimators, decomposition of condition b, EM variants, QWK diagnostics, attribution by predictor group (`server/`); EM variants in the artificial shift test and QWK diagnostics of the replications (`server_rev2/`) |
| `s8_rev2_fakeid_v3/` | Post hoc repetition of the checks with known answers with the analysis script version used at unblinding |

Run names follow `<system>_<variant>_r<repeat>`: `main` is the registered feature set, `noG`, `noSch` and `noGSch` drop gender, the school features or both, `sesHisced` and `escs` are the SES variants, `r2` to `r5` the split repeats, and `cut±1.96LE` the cut-score shifts by 1.96 link errors.

## Reproducing the results

```bash
bash run_all.sh local     # pooled estimates, tests, post hoc tables and figures from the stored results
bash run_all.sh server    # full pipeline from the public-use files
bash run_all.sh all       # both
```

The local stage reads `06_results/tables` and writes to `./regenerated` (set `OUT` to change it). It needs numpy, pandas, scipy and matplotlib. `recompute_pooled_p2.py` recomputes, for all 16 registered runs, the Rubin pooling over PVs, the Fay BRR variances, the Barnard–Rubin and Welch–Satterthwaite degrees of freedom, the intervals and the TOST/Holm decisions of RQ1 and RQ2 from the stored metric values, and compares them with the stored tables. The link-error variance of each quantity is taken from the column `var_le` of the stored tables, because it requires the 2025 plausible values; the between-draw variance of condition d is recomputed. With Python 3.13, numpy 2.5, pandas 3.0 and scipy 1.18 the 1,984 compared values agreed within 3.5e-12 and all decisions were identical; the script exits with an error if any difference exceeds 1e-9. The post hoc tables of `s8_rev1_p2_local.py` reproduced the stored ones exactly. The figures were redrawn from the same values; the images can differ slightly between matplotlib versions.

The server stage needs the OECD files listed in `run_all.sh` in `$PISA_ROOT/PISA`. It reruns every model fit. The steps were originally run one driver at a time; `run_all.sh server` chains them in the same order but has not been executed as a single run. Outputs appear in `$PISA_ROOT/code/out/p2_<step>`, which correspond to the folders of `06_results/tables`. `s5_00_extract_2022.py` is the 2022 extraction script of the companion study, unchanged.

The original environment was Python 3.11.9, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, LightGBM 4.7.0, scikit-learn 1.5.0, pyreadstat 1.3.8, pyarrow 16.1.0 and matplotlib 3.8.4. The versions recorded per step are in `06_results/tables/s6_05/versions_by_part.csv` and in the `versions*.json` files of each step. Seeds are fixed in the scripts: repeat `r` uses seed `r` for its outer school-grouped folds and for LightGBM, and seed `1000 r + f` for the inner folds of outer fold `f`; the link-error draws use seed 20261213 and the label draws of condition d seeds 1 to 50.

### Versions of the analysis script

`p2_s6_03_rq1_rq2.py` is included in the version that produced the registered 2022–2025 results (`P2_S6_03_V3`, SHA-256 `02c0efe4…`). The checks with known answers and the artificial shift test were run before unblinding with earlier versions of the same script (`P2_S6_03_V1`, `0de4ce6e…`, for `fake_identity` and `shift_test`; `P2_S6_03_V2`, `7bc6ce7e…`, for `fake_insample`), which were not preserved. Two post hoc runs with V3 cover them: `s8_rev2_fakeid_v3/` repeats the checks with known answers and gives deviations identical to those of V1 for all 14 checks, and part F of `s8_rev2_p2_server.py` (`s8_rev1/server_rev2/`) reproduces the registered shift-test errors of the unadjusted and EM-adjusted conditions (largest differences 9.8e-17 and 5.1e-16).

## Pipeline

1. `s5_00`, `s5_02` to `s5_04b`: extraction of 2022 and of 2025 without plausible values, comparability audit, precision of the margins.
2. `p2_s6_01`, `p2_s6_01b`: features, 2022 labels and hashed school folds for the five systems; SES variants.
3. `p2_s6_02`, `p2_s6_02b`: cross-fitted cumulative LightGBM models, 2022 out-of-fold and 2025 predictions, manifests.
4. `p2_s6_03` (modes `fake_identity`, `fake_insample`, `shift_test`), then `p2_s6_04` (unblinding) and `p2_s6_03` mode `real`: registered RQ1 and RQ2 analyses.
5. `p2_s6_05`: runtimes, versions, figures.
6. `s8_*`: post hoc analyses.

## License

The code (`05_code/`, `run_all.sh`) is released under the MIT License (`LICENSE`). The stored results (`06_results/`) and the figures (`figures/`) are released under CC BY 4.0 (`LICENSE-DATA`). Please cite the article when you use them.
