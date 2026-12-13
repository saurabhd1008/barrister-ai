# Changelog

## Unreleased

### Added
- Litigation Risk Prediction (`barrister_ai.risk_prediction`): the Legal Risk Predictor PoC served from the package, with feature code copied verbatim from the notebook and parity tests against its worked examples (Risk Scores 14 / 4 / 37).
- REST: `POST /barristerai/risk`, `GET /barristerai/risk/meta`.
- Web UI: Risk Assessment page at `/risk` (form, Risk Score, outcome split, drivers, model card, disclaimer), linked from the query page.
- CLI: `assess-risk`.
- `scripts/pipelines/risk_predictor/export_risk_model.py` and the exported `models/legal_risk_model.joblib` + `models/legal_risk_model_card.json`.
- Calcutta High Court (West Bengal) risk model: `features_calcutta.py`, `scripts/pipelines/risk_predictor/train_calcutta_model.py`, `models/legal_risk_model_calcutta.joblib` + card; `court` field on `POST /barristerai/risk`, `?court=` on `/barristerai/risk/meta`, `--court` on `assess-risk`, and a court selector (with Calcutta examples) on `/risk`. Tests in `tests/test_risk_calcutta.py`.
