# Industrial validation protocol — RC4
Status: proposed protocol, not executed. No real plant data have been supplied.

## Scope and prerequisites
Use one water-water countercurrent exchanger, with documented geometry, service, clean U, sensor calibration, operating envelope, cleaning records and historian timestamps. Obtain authorization for data use and anonymize asset identifiers. Do not upload confidential customer data to the public repository. Run locally in a controlled environment; no autonomous control.

## Data contract
Hourly UTC timestamps, hot/cold mass flow (kg/s), four terminal temperatures (°C), known cleaning events. Also collect pressure drops (Pa), pump electricity (kW), operating availability, fluid composition, maintenance cost and independent reference U if available. Document sensor accuracy, missing values, time alignment, bypasses, process disturbances and calibration history. Collect at least three complete fouling/cleaning cycles; preferably six or more spanning distinct operating regimes. These are proposed targets, not guarantees of statistical adequacy.

## Validation design
1. Freeze the current model, dependency versions, feature schema and evaluation plan before inspecting holdout outcomes. Compare actual geometry and operating range to nominal asset; recalibrate/retrain if different, never silently transfer coefficients.
2. Check energy reconciliation and measurement uncertainty. Obtain reference U from independently calibrated measurements and a documented heat-transfer method; disclose correlated errors if the reference shares sensors.
3. Use chronological train/calibration/test partitions by complete cycle, with a 336 h purge at boundaries. Keep final site/cycle holdout untouched. Build causal features and only score no-clean forecasts if no cleaning occurred in the target window.
4. Compare persistence, physical kinetics and hybrid ML at 24/168/336 h. Report MAE, RMSE, bias, skill vs physical baseline, coverage and interval widths; stratify by cycle, regime, cleaning history and horizon. Use cycle/block bootstrap, not IID intervals.
5. Test OOD rejection separately from fault detection. Report false alarm rate, abstention rate, fault recall and undetected faults using independently labeled events. Include sensor drift and shutdowns.
6. Assess hydraulic calculations against measured pressure drops at multiple flow rates and electricity against metered pump power. Fit geometry-specific losses only on calibration data.
7. Compare maintenance policies retrospectively on a common horizon using observed tariffs, downtime, cleaning efficacy and production loss. Do not claim causal savings from simulation alone. Progress to a supervised shadow-mode pilot with engineer approval.

## Proposed acceptance gates (agree with site before validation)
- No invalid or nonfinite outputs accepted; no maintenance recommendation during quality failure or OOD.
- Hybrid RMSE at least 10% below physical baseline at each horizon, or retain physical baseline when not justified. Agree absolute error tolerance from process requirements.
- Nominal target coverage 95%; report per-regime coverage, confidence intervals and abstention denominator. Lower than 90% in a relevant regime blocks decision use pending recalibration.
- Hydraulic pressure drop and pump power absolute relative error <=15% for independently metered, non-near-zero stable points; otherwise recalibrate.
- All recommendations reviewed by site engineer; safety and production constraints override economic estimates.
- Sign-off by process owner, instrumentation engineer and independent reviewer. No automatic scheduling or control.

## Deliverables
Data dictionary, provenance and calibration records, frozen model manifest, chronological split manifest, metrics and uncertainty by regime, fault confusion tables, hydraulic residual plots, economic sensitivity and signed pilot report. Document exclusions and failed gates. No industrial readiness claim until evidence exists.
