# Thermal AI 02 — Industrial Digital Twin (RC7.2 research candidate)

Research prototype for one nominal water-water countercurrent heat exchanger (80 m², clean U=650 W/m²K). All datasets and costs are synthetic. Not a safety system or autonomous controller. This is a release candidate, not a production-certified release.

## Run locally (Windows/Linux)
Python 3.12 recommended. From this folder:
```sh
python -m venv .venv
```
Activate `.venv\Scripts\activate` (Windows CMD) or `source .venv/bin/activate` (Linux/macOS), then:
```sh
python -m pip install -r requirements.txt
python scripts/rebuild_assets.py
python scripts/train.py data
python scripts/train_no_clean.py
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/ (dashboard), /docs (Swagger), /ready (model readiness). To test the integrated planner, upload `examples/history_maintenance.csv` in the history panel, analyze, then click **Evaluar mantenimiento desde historial**. The illustrative example recommends reviewing cleaning in 5 days. `examples/history.csv` is a separate example where a thermal residual alert blocks a recommendation. No recommendation is an intentional safe outcome, not a service failure.

## REST API
- `GET /health`, `/ready`, `/v1/schema`, `/v1/assurance`
- `POST /v1/soft-sensor`, `/v1/forecast`, `/v1/anomaly`, `/v1/history`, `/v1/maintenance`, `/v1/integrated-maintenance`
- History: `{ "rows": [...], "scheduled_cleaning": false }` (each row: timestamp, six measurements, boolean cleaning_event). First row marks a known cleaning event. Ordered hourly observations, max 2160, 73 observations since latest cleaning before forecasting. Supply UTC or consistent hourly timestamps. The initial demo is an example, not live telemetry.
- Forecast: exactly 46 named features (use `/v1/schema`). `scheduled_cleaning=true` explicitly selects nominal cleaning every 1800 h. Default false selects separate ML models trained on no-cleaning targets. `predicted_U` is diagnostic only when `usable_for_decision=false`; the dashboard suppresses the point estimate. OOD removes probabilistic intervals.
- Forecast uncertainty: `interval_95` is a nominal synthetic reference-domain interval; `shift_empirical_interval` is calibrated on separate synthetic shift campaigns in the no-cleaning mode; `scenario_envelope` is a nonprobabilistic physical sensitivity range for k=0.0002–0.0025 h⁻¹ and uncertainty in initial U; `screening_envelope` combines the latter two. None guarantees real coverage. Temporal dependence and small samples preclude distribution-free coverage claims.
- `POST /v1/integrated-maintenance`: history rows plus optional `energy_usd_kWh`, `maintenance_usd`, `minimum_U`. Compares a single cleaning at daily candidate times or deferral over a common 14-day horizon, using the conservative lower bound of the no-cleaning hybrid forecast and a physical post-cleaning model. Uses 90% removal, 8 h outage, current operating conditions and assumed maximum kinetic rate. Rejects a recommendation on current quality warnings, alarms, OOD, clipped predictions, unavailable forecasts or absence of feasible candidate. `nominal` is an independent steady-cycle reference, not an instruction. Human approval required. Does not optimize personnel, production, variable tariffs, or multiple cleanings.

## Reproduction of models and audit
From root, run in this order (rebuild assets first; never load untrusted joblib):
```sh
python scripts/train.py data
python scripts/train_no_clean.py
python scripts/calibrate.py
python scripts/stress.py --seed 13300 --output audit/shift_calibration
python scripts/calibrate_shift.py
python scripts/stress.py --seed 15300 --output audit
python -m pytest -q
```
Train and validation are chronological. Fixed Ridge alpha=100 for the three added no-cleaning models. Original three scheduled models use the original validation-selected alpha. Forecast reference widths derive from validation residuals; the original validation set also participated in scheduled model selection, so the interval is nominal rather than a strict conformal guarantee. OOD marginal thresholds derive from training/validation; a kinetic rule was added after exploratory campaigns. Final seed 15300 is separate from exploratory seeds 7300, 9300, 11300 and shift calibration seed 13300. A seed generates six 1200-hour campaigns. The no-cleaning forecast is only scored when no cleaning actually occurs in its target window; future cleaning is used solely in retrospective scoring, not as a predictor. Faults and true U are simulation labels, never features. See `AUDIT_RC3.md` for failures and limitations. Original six notebooks are bundled.

## Docker and release gate
```sh
docker build -t thermal-ai-02:rc7.2 .
docker run --rm --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges -p 127.0.0.1:8000:8000 thermal-ai-02:rc7.2
```
The container is configured for nonroot operation, health check, runtime-only dependencies and bounded concurrency. Docker build and runtime smoke checks passed in remote CI at commit 1c03852. CI has separate Python/browser, Docker and dependency-vulnerability jobs. Browser script: install playwright and Chromium, start uvicorn on port 8000, then `python scripts/browser_smoke.py`. Set `CHROMIUM_PATH` only if using a locally installed Chromium. The audit browser could not navigate to the local server due to an administrator policy. Remote CI passed at commit 1c03852 (64 Python tests, browser smoke test, Docker and dependency audit). The static RC4 demo was successfully deployed via GitHub Pages in run 49398541833, attempt 2.

## Public deployment prerequisites
Choose license and repo visibility before publishing; no new license was assumed. Run the CI jobs and resolve findings, perform browser interactions and an independent security review, then deploy the same Docker image to a managed HTTPS container host. Configure authentication and authorization, reverse-proxy rate limiting/request timeouts, monitoring, model provenance, dependency/image scanning and a privacy policy before accepting any customer data. For a public research demo use only synthetic data and enforce resource limits. This prototype has no authentication, persistence or multi-tenant isolation. Basic security middleware bounds write bodies to 2 MB, enforces JSON and same-origin browser writes, sets headers, and sanitizes validation errors; it is not a full production security system. Remote pip-audit reported no known vulnerabilities at commit 1c03852; this is not a comprehensive security review.

## Browser engineering toolkit — RC7.2
The static site runs the nominal six StandardScaler/Ridge pipelines using exported coefficients, with the original physical projection and OOD screening. Supply all 46 causal features. Editing sensor fields alone does not create a valid ML history. The integrated maintenance examples remain precomputed. The independent design calculator supports configurable countercurrent thermal calculations and equivalent circular-pipe Darcy-Weisbach losses; it is not a shell-side rating or pump-selection tool. ML is restricted to the nominal 80 m² reference asset. Changed form results are invalidated until recalculated.

Build after the local reconstruction commands:
```sh
python scripts/build_public_demo.py
python -m http.server 8080 --bind 127.0.0.1 --directory public-demo
```
Open http://127.0.0.1:8080/. In another terminal install Playwright and run:
```sh
python -m pip install playwright
python -m playwright install chromium firefox webkit
python scripts/public_demo_smoke.py
python scripts/rc4_browser_audit.py
```
The RC4 workflow is configured for numerical parity, three browsers, three viewport widths, and downloadable synthetic assets. RC4 build passed 64 Python tests, numerical parity and Chromium/Firefox/WebKit at three viewport widths. See [Actions](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions). Historical approved RC3 run: [49395012536](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49395012536). Public demo: https://foreronicolas2020-cyber.github.io/thermal-ai-02-industrial-digital-twin/ . RC7.2 deployment and browser build tests succeeded at b270cbb; the independent live check of the revised build is a separate release gate. The backend retains the /v1 API contract. RC4 remains the historical published prerelease.

## Industrial validation and licensing
All current evidence is synthetic. See [industrial validation protocol](docs/INDUSTRIAL_VALIDATION.md) and [commercial and licensing proposal](docs/COMMERCIAL_STRATEGY.md). No new license grant is implied by these documents.

## RC4 verified distribution
- [Successful RC4 build and deployment](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49398541833)
- [Browser demo ZIP](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49398541833/artifacts/16811958824)
- [Reconstructed synthetic assets ZIP](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49398541833/artifacts/16812392401)
Artifacts expire according to GitHub retention policy. No industrial validation or new license grant is implied.

## RC5–RC7.2 engineering capabilities
- Local CSV historian: up to 2160 hourly measurements, known cleaning reset, 46 causal features and six portable Ridge pipelines. No uploads to the static site's server.
- Independent inverse countercurrent design, equivalent-pipe hydraulics, stationary cleaning-cycle Pareto optimization and deterministic disturbance simulator. These are nominal engineering calculations, not equipment certification.
- Statistical diagnostics: balance CUSUM, flow change, apparent fouling kinetics; screening hypotheses, not causal fault identification.
- Drift monitor: training-only ten-variable PSI reference, quality-filtered history, heuristic thresholds; distribution shift is not measured prediction error.
- Exported JSON includes build revision and model/reference SHA-256 identifiers; changed inputs invalidate dependent results.
- ML benchmark: run `python scripts/benchmark_models.py` after rebuilding assets. Ridge won all six validation comparisons; Random Forest and histogram gradient boosting remain experimental. Isolation Forest sensitivity probes do not support promotion as a primary detector.
- [RC7.2 validation and benchmark results](docs/RC72_VALIDATION.md)
- [Verified RC7.2 browser build](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425666679)
- [Verified benchmark](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425530675)
- [RC7.2 browser ZIP](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425666679/artifacts/16827470763)
- [RC7.2 reconstructed assets](https://github.com/foreronicolas2020-cyber/thermal-ai-02-industrial-digital-twin/actions/runs/49425666679/artifacts/16827560775)

The above runs precede the application version correction; check the latest CI and independent live verification before claiming a new release. No new license or industrial validation is implied.
