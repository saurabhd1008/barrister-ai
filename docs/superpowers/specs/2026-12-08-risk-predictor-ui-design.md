# Litigation Risk Predictor — UI & API integration design

Date: 2026-12-08 · Owner: Prudhvi · Status: draft for approval

## Intent

Bring the Legal Risk Predictor PoC (`open_india_law/legal_risk_predictor/legal_risk_predictor_poc.ipynb`)
into the Barrister-AI codebase as a first-class feature: a **Risk Assessment form** in the web UI backed by a
REST endpoint, built the same way as the existing query feature (FastAPI API on :8000, FastAPI-served HTML UI
on :8080, `src/barrister_ai/<module>` package, unittest tests). Mainly for the capstone demo and for
teammates to call from their own code.

The user describes a Delhi High Court case and chooses their side; they get the notebook's `assess_case()`
report: Risk Score (0–100 = P(favourable)), band, P(favourable / unfavourable / no clear winner),
decisiveness, conditional win rate, confidence with notes, and the top drivers.

## Goals

- Same numbers as the notebook for the same inputs (parity with the notebook's worked examples b, c, d).
- Runs from the repo with no dependency on the notebook, `__main__`, or the 2 GB parquet at runtime.
- A user who is not a data scientist can fill the form without knowing the judgment-header format.
- Fits the repo's conventions: `create_*_app` factories with injection, lazy model loading, camelCase JSON,
  CLI subcommand, unit tests that run without heavy services.

## Non-goals

- No retraining or model changes; the evaluated PoC model is used as-is (trained ≤2023, recalibrated Q1 2024).
- Not routed through the natural-language query box / intent classifier (possible later: a `RiskAgent`
  calling the same `assess_case()`).
- No auth, persistence, or history of assessments.

## Anti-goals

- Reading as legal advice: every result carries a plain disclaimer and the model's measured test accuracy.
- Silently diverging from the notebook's feature code (that would invalidate the reported metrics).
- Feeding post-decision information to the model (the leakage guards in `clean_header` stay intact).

## Approaches considered

1. **Separate Risk Assessment form + `/barristerai/risk` endpoint** — explicit structured inputs, clean
   display of drivers; sits beside the query box rather than in it. **Chosen** by Prudhvi.
2. Fourth intent in the query box (RiskAgent extracts fields from free text) — fits the agentic flow but
   degrades predictions when fields are guessed and requires retraining the intent classifier.
3. Standalone app (like `precedent_search/web_app.py`) — fastest, but does not integrate with the main
   package, CLI, or tests.

## Constraints found

- `legal_risk_model.joblib` pickles the notebook's `Prep` class as `__main__.Prep` and holds pandas 3
  `Index` objects; the repo pins `pandas<3`. → One-off **export step** produces a portable bundle.
- The confidence check needs training counts per case type (`CT_SUPPORT`), which were not saved.
  → The export step recomputes them from the parquet with the notebook's exact split (seed 42).
- The sklearn estimators were pickled with scikit-learn 1.9.0 / numpy 2.4. The export records these
  versions; the loader warns on a mismatch. Documented as a runtime requirement of this feature.

## Design

### Package `src/barrister_ai/risk_prediction/`

- `features.py` — the notebook's feature code copied verbatim (`clean_header`, `counsel_status`,
  `party_kind`, `case_type_of`, `build_features`, regexes) plus `compose_header()` (below).
- `model.py` — `RiskModel`: loads the portable bundle; re-implements `Prep.linear/tree/text` on the stored
  fitted objects; `predict_proba`, base-rate `adjust`, `band`, `confidence`, `risk_score`,
  `explain` (feature-group ablation, same `NEUTRAL` groups), and `assess(...) -> dict`.
  Module-level lazy, thread-safe singleton `get_risk_model()` and convenience `assess_case(...)`.
- Default model path `models/legal_risk_model.joblib`, overridable by env `RISK_MODEL_PATH`
  (added to `config.py`).

### Export script `scripts/pipelines/risk_predictor/export_risk_model.py`

Run once with the notebook's environment (anaconda Python). Reads the original joblib + parquet; writes:
- `models/legal_risk_model.joblib` — dict of plain Python values + sklearn estimators
  (`tfidf`, `ohe`, `scaler`, `lr_model`, `text_lr`, `gb_model`), `top` lists, `year_fill`, `cat_levels`,
  `bias`, `best`, `case_type_support`.
- `models/legal_risk_model_card.json` — trained-on text, library versions, test metrics from
  `model_metrics.csv`, and the case-type list with counts (feeds the form's case-type suggestions).

### API (`api/app.py`)

- `POST /barristerai/risk` (+ `/baristerai/risk` alias, matching the existing typo route). Body:
  `{ side: "petitioner"|"respondent", caseType, petitioner, respondent, dateOfRegistration,
  petitionerCounsel, respondentCounsel, description? }`. Dates accepted as `yyyy-mm-dd` (HTML date input)
  or `dd-mm-yyyy`. Returns the assessment dict with snake_case keys (matching existing responses such as `above_threshold`) plus `drivers` as an ordered list of
  `{feature, points}`, and `model` info (trained-on, test accuracy).
- `GET /barristerai/risk/meta` — case types (with counts), sides, model card summary.
- `create_api_app(..., risk_assessor=None)` injection for tests; 400 on validation errors, 503 if the model
  file is missing.

### Form → model input (`compose_header`)

The model's strongest input is the judgment header text, whose format users won't know. The form asks for
structured fields and composes a header in the notebook's own example format:
`IN THE HIGH COURT OF DELHI AT NEW DELHI + {caseType} {petitioner} ..... Petitioner Through: {counsel}
versus {respondent} ..... Respondent Through: {counsel}`. Counsel choices: *Advocate (name optional)*,
*None*, *In person*. An optional "paste the case header" field overrides the composed text for users who
have the real header. (Builder's call: chosen so the counsel features are set correctly.)

### UI

- New template `ui/templates/risk.html`, served at `GET /risk` by the existing UI app with the same
  `BARRISTER_API_URL` injection; a small link between `/` and `/risk`. Visual language of the existing
  `index.html` (cream background, navy buttons, gold focus).
- Form: side toggle, case type (searchable list from `/meta`, free text allowed), petitioner, respondent,
  counsel for each side, filing date, optional header paste; "Assess risk" button.
- Result: Risk Score as the headline number with band and confidence badge; one stacked bar for
  favourable / no clear winner / unfavourable; decisiveness and conditional-win-rate tiles; diverging bar
  list of top drivers (points of Risk Score); confidence notes; disclaimer + model card line
  (test accuracy 50%, mean AUC ≈ 0.65 on Apr 2024–2025 decisions).
- "Try an example" buttons pre-fill the notebook's bail (with/without counsel) and writ examples.

### CLI

`barrister-ai assess-risk --side petitioner --case-type "BAIL APPLN." --petitioner ... --respondent ...
[--description ...] [--filed dd-mm-yyyy]` → JSON.

### Tests (`tests/test_risk_prediction.py`)

- Feature functions (pure): header cleaning removes outcome words/dates; counsel/party parsing; composed
  header round-trips through `counsel_status`.
- Model parity (skipped if the model file is absent): notebook examples b/c/d give Risk Scores 14 / 4 / 37
  and the same bands.
- API with an injected stub assessor: 200 shape, 422 on bad side, 400 on bad date or empty request, alias route, meta route.
- UI: `/risk` serves the form and injects the API URL; existing UI/API tests still pass.

### Docs

README quick-start lines, ARCHITECTURE section 8, CHANGELOG entry.

## Left to the builder

Exact CSS, driver label wording, and error copy.
