# Litigation Risk Predictor UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the Legal Risk Predictor PoC as a Risk Assessment form (`/risk`) and REST endpoint (`/barristerai/risk`) inside Barrister-AI.

**Architecture:** A one-off export script turns the notebook's pickle into a portable bundle in `models/`. A new `barrister_ai.risk_prediction` package holds the notebook's feature code verbatim plus a `RiskModel` that reproduces `assess_case()`. The existing FastAPI API and UI apps gain a risk endpoint and page; the CLI gains `assess-risk`.

**Tech Stack:** Python ≥3.11, scikit-learn 1.9.x, pandas <3, numpy ≥2, FastAPI, vanilla HTML/JS/CSS, unittest/pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-risk-predictor-ui-design.md`

## Global Constraints

- Feature code is copied verbatim from notebook cell 9; no behavioural edits (parity with reported metrics).
- Runtime never imports from the notebook, `__main__`, or reads the parquet.
- Request fields camelCase (like `queryText`); response keys snake_case (like existing `above_threshold`, `all_scores`).
- Routes: `POST /barristerai/risk`, alias `POST /baristerai/risk` (hidden from schema), `GET /barristerai/risk/meta`.
- Model path `models/legal_risk_model.joblib`, env override `RISK_MODEL_PATH`; card `models/legal_risk_model_card.json`.
- Every result carries the disclaimer: "Statistical estimate from past Delhi High Court decisions. Not legal advice."
- Model card numbers: test (Apr 2024–2025) accuracy 0.503, mean one-vs-rest AUC 0.645.
- Commits only when Prudhvi asks (user rule); work stays on branch `feature/risk-predictor`.
- Test env: `.venv` (gitignored); run with `PYTHONPATH=src .venv/bin/python -m pytest`. 16 pre-existing failures in test_api / test_intent_* are out of scope.

## Review Focus

1. Pasted header containing decision words ("DISMISSED", "allowed") must not change the score → test in Task 2.
2. Case type typed in lowercase / with case number ("bail appln. 12/2025") must equal the canonical type → test in Task 2.
3. Request with no case type, no parties and no description → 400 "Provide at least …", not a garbage score → test in Task 4.
4. Model file missing → 503 with a message naming the export script; UI shows it → test in Task 4.
5. Unparseable or impossible filing date ("31-02-2025", "tomorrow") → 400; empty date allowed → test in Task 4.

---

### Task 1: Portable model bundle (export script)

**Files:**
- Create: `scripts/pipelines/risk_predictor/__init__.py`, `scripts/pipelines/risk_predictor/export_risk_model.py`
- Output: `models/legal_risk_model.joblib`, `models/legal_risk_model_card.json`

**Interfaces:**
- Produces bundle dict keys: `tfidf, ohe, scaler, lr_model, text_lr, gb_model` (sklearn objects); `top: {"case_type": list[str], "judge": list[str]}`; `year_fill: float`; `cat_levels: dict[str, list[str]]`; `bias: list[float]` (WIN, LOSE, NO_CLEAR); `best: "avg"`; `classes: ["WIN","LOSE","NO_CLEAR"]`; `case_type_support: dict[str,int]`; `versions: {sklearn, numpy, pandas}`; `trained_on: str`.
- Card JSON: `{trained_on, versions, test_metrics: {accuracy, macro_f1, auc_win, auc_lose, auc_no_clear, mean_auc, log_loss}, case_types: [{case_type, n}] (sorted desc, n ≥ 20), bands: [...]}`.

- [ ] **Step 1:** Write `export_risk_model.py` (argparse: `--source-model`, `--parquet`, `--metrics`, `--out-dir`; defaults to the open_india_law paths). Unpickle with a stub `Prep` registered on `__main__`. Recompute train-split case-type counts exactly as notebook cells 3, 5, 12 (dedupe on `case_id` by `chunk_index`, map outcomes, `decision_date` parse with mid-year fallback, `default_rng(42)` 10% val draw over pre-2024 rows in index order), using `case_type_of` imported from Task 2's module.
- [ ] **Step 2:** Self-check in script: the top 80 of the recomputed counts equal `prep.top["case_type"]` as a set; train row count == 192,117. Abort on mismatch.
- [ ] **Step 3:** Run `/opt/anaconda3/bin/python scripts/pipelines/risk_predictor/export_risk_model.py`. Expected: both files written, self-check "OK", bundle < 10 MB.
- [ ] **Step 4:** Verify load in repo env: `.venv/bin/python -c "import joblib; b=joblib.load('models/legal_risk_model.joblib'); print(sorted(b))"` prints keys, no `__main__` error.

### Task 2: Feature code (`features.py`)

**Files:**
- Create: `src/barrister_ai/risk_prediction/__init__.py`, `src/barrister_ai/risk_prediction/features.py`
- Test: `tests/test_risk_prediction.py` (class `TestFeatures`)

**Interfaces:**
- Produces: `clean_header(desc) -> str`, `counsel_status(desc, side: "p"|"r") -> str`, `party_kind(name) -> str`, `case_type_of(title) -> str`, `build_features(df: pd.DataFrame) -> pd.DataFrame`, constants `CAT`, `NUM`, and `compose_header(case_type: str, petitioner: str, respondent: str, petitioner_counsel: str = "advocate", respondent_counsel: str = "advocate", filing_year: int | None = None) -> str`.
- `compose_header` format (counsel ∈ `advocate|none|in_person`):
  `"IN THE HIGH COURT OF DELHI AT NEW DELHI + {CASE_TYPE} 1/{year} {PETITIONER} ..... Petitioner Through: {X} versus {RESPONDENT} ..... Respondent Through: {Y}"` with X/Y = `"Counsel, Advocate"` / `"None"` / `"In Person"`; year = filing_year or current year (keeps `n_matters` = 1 as in real headers). Blank party → omitted name.

- [ ] **Step 1: Failing tests**
  - `test_clean_header_strips_outcome_words_and_digits`: `"X ..... Petitioner Through: Mr A versus STATE ..... Respondent Through: APP DISMISSED 12/2024"` → result contains no `DISMISS`, no digits.
  - `test_counsel_status`: `"... Petitioner Through: None versus ..."` → `"none"`; `"Petitioner in person"` → `"in_person"`; no marker → `"unknown"`.
  - `test_party_kind`: `"STATE (GOVT. OF NCT OF DELHI)"`→`STATE`, `"UNION OF INDIA & ORS."`→`UNION`, `"ACME INFRA PVT. LTD."`→`COMPANY`, `""`→`UNKNOWN`, `"RAHUL KUMAR"`→`INDIVIDUAL`.
  - `test_case_type_normalises_case_and_number`: `case_type_of("bail appln. 12/2025") == case_type_of("BAIL APPLN.") == "BAIL"`… assert equals `case_type_of("BAIL APPLN.")` (verbatim regex decides the token).
  - `test_compose_header_round_trips_counsel`: for each counsel pair, `counsel_status(compose_header(...), "p"/"r")` returns `counsel/none/in_person` respectively.
  - `test_build_features_columns`: one-row frame → columns ⊇ `CAT + NUM + ["header"]`, `filing_year == 2025` for `"15-03-2025"`.
- [ ] **Step 2:** Run `PYTHONPATH=src .venv/bin/python -m pytest tests/test_risk_prediction.py -k Features -q` → FAIL (import error).
- [ ] **Step 3:** Copy cell 9 verbatim into `features.py`; add `CAT`, `NUM`, `compose_header`.
- [ ] **Step 4:** Re-run → PASS.

### Task 3: Model and `assess_case`

**Files:**
- Create: `src/barrister_ai/risk_prediction/model.py`
- Modify: `src/barrister_ai/config.py` (add `RISK_MODEL_PATH`, `RISK_MODEL_CARD_PATH`, env `RISK_MODEL_PATH`), `src/barrister_ai/risk_prediction/__init__.py`
- Test: `tests/test_risk_prediction.py` (class `TestRiskModelParity`, skipped if model file absent)

**Interfaces:**
- Consumes: Task 1 bundle keys; Task 2 functions.
- Produces:
  - `class RiskModelNotAvailable(RuntimeError)`
  - `class RiskModel` with `from_path(path: Path | None = None, card_path: Path | None = None) -> RiskModel`, `predict_proba(X: pd.DataFrame) -> np.ndarray` (cols WIN, LOSE, NO_CLEAR, recalibrated), `explain(X, side) -> list[dict]`, `assess(*, side, case_type="", petitioner="", respondent="", date_of_registration="", description="", petitioner_counsel="advocate", respondent_counsel="advocate") -> dict`, `meta() -> dict`.
  - `get_risk_model() -> RiskModel` (lock-guarded lazy singleton; raises `RiskModelNotAvailable` naming the export script), `assess_case(**kwargs) -> dict`.
  - `assess()` result keys: `side, risk_score (int), p_favourable, p_unfavourable, p_no_clear_winner (float 0–1), decisiveness (int), conditional_win_rate (float), band, confidence ("High"|"Medium"|"Low"), confidence_notes (list[str]), drivers (list of {feature, points}, sorted by |points| desc), features_used (case_type, pet_kind, res_kind, pet_counsel, res_counsel, judge, filing_year), header_used (str), header_composed (bool), model ({trained_on, test_accuracy, test_mean_auc}), disclaimer`.
  - `date_of_registration` here is `dd-mm-yyyy` (API converts). Empty `description` → `compose_header(...)`.
  - `side` not in petitioner/respondent → `ValueError`.
- Band rules, confidence rules (`< 300` training cases), NEUTRAL groups and `adjust` copied from notebook cells 21, 24, 27; `predict_proba` = average of LR and stacked GB, then `adjust(P, bias)`.
- Sklearn version mismatch vs `bundle["versions"]` → `warnings.warn`, not an error.

- [ ] **Step 1: Failing parity tests** (descriptions copied verbatim from notebook cells 31–32):
  - `test_notebook_example_b_bail_with_counsel`: `risk_score == 14`, `band == "Unfavourable"`, `confidence == "High"`, first driver `"case description text"` with points ≈ −10.0 (±0.2).
  - `test_notebook_example_c_bail_no_counsel`: `risk_score == 4`, `band == "Strongly unfavourable"`.
  - `test_notebook_example_d_writ_respondent`: `risk_score == 37`, `band == "Balanced / uncertain"`, `conditional_win_rate` ≈ 0.67.
  - `test_outcome_words_do_not_change_score`: example b description + `" DISMISSED ALLOWED"` → same `p_favourable` (abs diff < 1e-9).
  - `test_composed_header_used_when_description_blank`: `header_composed is True`, `header_used` contains `"Petitioner Through"`.
  - `test_invalid_side_raises`: `side="judge"` → `ValueError`.
  - `test_missing_model_raises_clear_error`: `RiskModel.from_path(Path("/nonexistent"))` → `RiskModelNotAvailable` with `"export_risk_model.py"` in message.
- [ ] **Step 2:** Run `-k RiskModel` → FAIL.
- [ ] **Step 3:** Implement `model.py`; config additions.
- [ ] **Step 4:** Re-run → PASS (scores 14 / 4 / 37).

### Task 4: API endpoints

**Files:**
- Modify: `src/barrister_ai/api/app.py`, `src/barrister_ai/api/__init__.py` (export `RiskRequest`)
- Test: `tests/test_risk_api.py`

**Interfaces:**
- Consumes: `get_risk_model()`, `RiskModelNotAvailable`.
- Produces: `class RiskRequest(BaseModel)`: `side: Literal["petitioner","respondent"]`, `caseType: str = ""`, `petitioner: str = ""`, `respondent: str = ""`, `petitionerCounsel: Literal["advocate","none","in_person"] = "advocate"`, `respondentCounsel` (same), `dateOfRegistration: str = ""`, `description: str = Field("", max_length=10000)`; other strings `max_length=500`.
- `create_api_app(query_processor=None, risk_service=None)`; `risk_service` is any object with `.assess(**kwargs) -> dict` and `.meta() -> dict`; default resolves `get_risk_model()` lazily per request.
- `parse_registration_date(value: str) -> str` → returns `dd-mm-yyyy` or `""`; accepts `yyyy-mm-dd` or `dd-mm-yyyy`; anything else → `ValueError`.
- Errors: all of caseType/petitioner/respondent/description blank → 400 `"Provide at least a case type, a party, or the case header."`; bad date → 400; `ValueError` from assess → 400; `RiskModelNotAvailable` → 503 with its message; pydantic → 422.

- [ ] **Step 1: Failing tests** (stub service records kwargs, returns `{"risk_score": 50}`):
  - `test_risk_endpoint_passes_snake_case_kwargs`: POST camelCase body → 200, stub received `case_type`, `petitioner_counsel`, `date_of_registration == "15-03-2025"` for input `"2025-03-15"`.
  - `test_risk_alias_route`: `/baristerai/risk` → 200.
  - `test_risk_rejects_empty_request`: only `side` → 400, detail contains `"Provide at least"`.
  - `test_risk_rejects_bad_date`: `"31-02-2025"` and `"tomorrow"` → 400.
  - `test_risk_rejects_bad_side`: `side="judge"` → 422.
  - `test_risk_meta_route`: GET `/barristerai/risk/meta` → stub meta JSON.
  - `test_risk_model_missing_returns_503`: service whose `assess` raises `RiskModelNotAvailable("run export_risk_model.py")` → 503, message in detail.
  - `test_risk_end_to_end_with_real_model` (skip if model absent): example b fields via API → `risk_score == 14`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run `tests/test_risk_api.py tests/test_ui.py` → PASS; existing test_api results unchanged (same 2 pre-existing failures).

### Task 5: Risk Assessment page

**Files:**
- Create: `src/barrister_ai/ui/templates/risk.html`
- Modify: `src/barrister_ai/ui/app.py` (shared `_render_template(name, api_base_url)`; `get_risk_html_path()`, `load_risk_html(api_base_url=None)`; routes `GET /risk`, `/risk.html`), `src/barrister_ai/ui/__init__.py`, `src/barrister_ai/ui/templates/index.html` (small top-right link "Risk Assessment →" to `/risk`, nothing else changed)
- Test: `tests/test_ui.py` (add cases)

**Interfaces:**
- Consumes: `POST {API}/barristerai/risk`, `GET {API}/barristerai/risk/meta` (Task 4 shapes).

- [ ] **Step 0:** Load the `dataviz` skill before writing the result visuals.
- [ ] **Step 1: Failing tests:** `test_risk_page_served` (`/risk` 200, contains `riskForm`, `/barristerai/risk`, `Not legal advice`); `test_risk_page_injects_api_url` (`create_app(api_base_url="http://localhost:9000/")` → `window.BARRISTER_API_URL = "http://localhost:9000";` on `/risk`); `test_home_links_to_risk` (`href="/risk"` in `/`). Existing four UI tests unchanged.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Build page per spec "UI" section (same palette as `index.html`: bg `#f7f5f0`, navy `#142538`, gold `#b99a62`); case-type `<datalist>` from `/meta`; three example buttons (notebook b, c, d); results: score headline + band + confidence badge, stacked probability bar, two tiles, diverging driver bars (top 6), confidence notes, "How this was computed" `<details>` with `header_used` and `features_used`, disclaimer + model-card line; error box for 4xx/5xx using `detail`. Escape all user/text output (no `innerHTML` with unescaped data).
- [ ] **Step 4:** Run → PASS. **Step 5:** Manual: start API :8000 and UI :8080 from `.venv`, open `/risk`, run all three examples; screenshot via `qlmanage`/browser and check scores 14 / 4 / 37 render.

### Task 6: CLI and docs

**Files:**
- Modify: `src/barrister_ai/main.py`, `README.md`, `docs/ARCHITECTURE.md`, `docs/CHANGELOG.md`
- Test: `tests/test_risk_prediction.py` (`TestCLI`)

- [ ] **Step 1: Failing test** `test_cli_assess_risk_prints_json` (patch `barrister_ai.main.assess_case` to return `{"risk_score": 14}`; `main(["assess-risk","--side","petitioner","--case-type","BAIL APPLN."])` → 0, stdout JSON has `risk_score`).
- [ ] **Step 2:** Implement subcommand `assess-risk` with flags `--side` (required), `--case-type`, `--petitioner`, `--respondent`, `--petitioner-counsel`, `--respondent-counsel` (choices advocate/none/in_person), `--filed` (dd-mm-yyyy or yyyy-mm-dd, via `parse_registration_date`), `--description`.
- [ ] **Step 3:** Docs: README feature list item 6 + quick-start lines (export once, `assess-risk`, open `http://127.0.0.1:8080/risk`); ARCHITECTURE section 8 `risk_prediction/`; CHANGELOG entry.
- [ ] **Step 4:** Full suite: `PYTHONPATH=src .venv/bin/python -m pytest -q tests` → all new tests pass; failures limited to the 16 pre-existing ones.
