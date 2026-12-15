# RC7.2 consolidation — 14 December 2026 (Colombia)
Scope: synthetic research prototype; not industrial certification. Evidence refers to the tested commits, not future changes.

## Verified gates
- Backend, Docker, runtime dependency audit: [49425666864](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425666864), commit b270cbb3a2ee1d3f0dfb6a504caaeecd1f15eb34. 64 Python tests, two warnings; no known runtime dependency vulnerabilities reported.
- Browser parity, historian, inverse design, Pareto, simulation, CUSUM, PSI, stale exports, 3 browsers x 3 widths and Pages deployment: [49425666679](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425666679), same commit. Build and deploy successful. Independent live browser checks for RC7.2 remain separate from build tests.
- Benchmark: [49425530675](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425530675). Chronological purged split, validation-only model selection. Synthetic data only.

## Held-out RMSE (W/m²K)
| Mode | Horizon h | Physics | Persistence | Ridge | Random Forest | HistGradientBoosting |
|---|---:|---:|---:|---:|---:|---:|
| Scheduled | 24 | 1.0153 | 22.3133 | 0.3741 | 0.5829 | 0.5541 |
| Scheduled | 168 | 0.8510 | 56.8411 | 0.3697 | 0.5240 | 0.4973 |
| Scheduled | 336 | 0.7231 | 77.1790 | 0.3797 | 0.4850 | 0.4710 |
| No cleaning | 24 | 1.0212 | 3.4806 | 0.3587 | 0.5800 | 0.5504 |
| No cleaning | 168 | 0.8698 | 19.5867 | 0.3210 | 0.5098 | 0.4778 |
| No cleaning | 336 | 0.7627 | 38.0296 | 0.2570 | 0.3990 | 0.3883 |

Ridge wins all six validation comparisons and reduces held-out RMSE relative to physics by 47.5–66.3%. Retain existing deployed models; benchmark candidate hyperparameters need not match deployed models exactly. No new promotion or recalibration from test scores. XGBoost was not evaluated.

## Isolation Forest
Nominal held-out flag rate 1.92%; balance offset 16.01%; flow shift 6.60%; slope shift 13.72%. Independent synthetic feature perturbations are not physically consistent labeled faults; these rates are not industrial recall. Experimental only. Retain physical/statistical screening.

## Distribution monitoring
Training-only ten-variable reference; PSI thresholds heuristic; exclude quality-warning observations, count exclusions. No claim of predictive accuracy degradation without observed labels. Autocorrelation, cycle age and operating regimes can shift distributions.

## Release constraints
No real plant validation, no license grant, no autonomous control, no production security certification. Existing RC4 prerelease is immutable reference; RC7.2 code on main is newer. Further changes require fresh CI and independent live checks. Backend API contract remains /v1; application build version is distinct from scientific model calibration version.
