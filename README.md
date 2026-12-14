# Thermal AI 02 — Industrial Digital Twin

Physics-informed AI digital twin for industrial heat exchangers, featuring hybrid machine learning, fouling prediction, virtual sensors, anomaly detection, uncertainty quantification, and predictive maintenance optimization. Built with Python, FastAPI, and MLOps practices.

**Status:** v1.0.0-rc3 research prototype; repository import in progress. This repository is not yet a runnable deployment.

## Scientific scope
- Countercurrent water–water heat exchanger, effectiveness–NTU model and energy reconciliation.
- Causal temporal features and hybrid residual learning for 24, 168 and 336 hours.
- Out-of-distribution screening, empirical prediction intervals and conservative scenario envelopes.
- Advisory maintenance planning, subject to human review.

## Validation baseline
The local RC3 package reported 64 passing tests and six trained models. Synthetic stress testing is not real-plant validation. Docker, browser interactions, dependency audit and public deployment require remote verification.

## Architecture
Python, FastAPI, Pydantic, scikit-learn, Joblib, HTML/CSS/JavaScript, pytest, Docker and GitHub Actions.

## Release gates
Import the audited RC3 source and artifacts, reproduce local tests in CI, verify Docker and browser smoke tests, audit dependencies, and deploy a public demo. Do not tag a stable release until these gates have been reviewed.

**Not a process-control or safety instrumented system.**
