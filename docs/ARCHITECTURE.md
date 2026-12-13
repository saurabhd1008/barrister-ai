# Barrister-AI Architecture

## Overview

Barrister-AI uses a `src/` package layout (`src/barrister_ai`) separating production application modules from runnable pipeline scripts (`scripts/`), datasets (`data/`), experiments (`notebooks/`), and tests (`tests/`).

## Core Modules (`src/barrister_ai/`)

### 1. Configuration (`config.py`)
Centralizes directory paths (`ROOT_DIR`, `DATA_DIR`, `KNOWLEDGE_BASE`, `ACTS_DATA_DIR`, `PRECEDENTS_DIR`, `REPORTS_DIR`) and environment-driven configuration dataclasses (`DatabaseConfig`, `LLMConfig`, `QdrantConfig`, `Settings`).

### 2. Citation Validation (`citation_validation/`)
Broken into small, testable submodules with dependency injection:
- `parser.py`: Extracts `Act_Name`, `Year`, `Section`, `Sub-section`, and `Proposition` via regex (`parse_citation`, `extract_citation_details`).
- `db/`:
  - `models.py`: SQLAlchemy `ActMetadata` and `Section` models plus lazy engine/session helpers (`init_db`, `create_session_factory`).
  - `repository.py`: `ActRepository` and `get_sections_by_act_and_year` for corpus verification.
  - `schema.sql`: Canonical PostgreSQL `legal` schema DDL.
- `llm_client.py`: `CitationLLMClient` and `validate_citation_locally` calling an OpenAI-compatible inference endpoint grounded strictly on retrieved Act context.
- `validator.py`: `CitationValidator` orchestrating parsing -> DB lookup -> LLM verification.
- `vector_store/qdrant_store.py`: `ActVectorStore` for Qdrant indexing and metadata-filtered semantic search over Act sections.
- `ingestion/`:
  - `postgres_loader.py`: CSV-to-PostgreSQL ingestion (`ingest_csv_to_postgres`).
  - `india_code_scraper.py`: India Code DSpace API scraper and Act PDF downloader.

### 3. Precedent Retrieval (`retrieval/`)
- `tfidf_search.py`: `LegalPrecedentSearchEngine` building TF-IDF vectors over legal case fields and ranking candidates by cosine similarity.

### 4. Query Classification (`classification/`)
- `case_type.py`: `CaseTypeClassifier` encoding legal queries with SentenceTransformers (`all-MiniLM-L6-v2`) and classifying case domains using `LogisticRegression` or incremental `SGDClassifier`.

### 5. REST API (`api/`)
- `app.py`: FastAPI REST API (`create_api_app`, `app`), Uvicorn runner (`serve_api`), and query processor (`process_query`) with `GET /health` and `POST /baristerai/query`.
- Risk routes: `POST /barristerai/risk` (`RiskRequest`; alias `/baristerai/risk`) and `GET /barristerai/risk/meta`. `create_api_app(risk_service=...)` accepts any object with `assess(**kwargs)` / `meta()` for tests; the default loads the risk model lazily, so the API starts without it (risk routes then return 503).

### 6. Web UI (`ui/`)
- `app.py`: FastAPI Web UI server (`create_app`, `app`, `serve_ui`) and template loaders (`load_home_html`, `load_risk_html`) serving `index.html`, `/risk` and `/health`.
- `templates/index.html`: Legal query submission interface calling `${API_BASE_URL}/baristerai/query`.
- `templates/risk.html`: Litigation Risk Assessment form calling `${API_BASE_URL}/barristerai/risk` and `/barristerai/risk/meta`.

### 7. CLI Entry Point (`main.py`)
Provides subcommands: `info`, `parse-citation`, `validate-citation`, `search`, `assess-risk`, `serve-api`, and `serve-ui`.

### 8. Litigation Risk Prediction (`risk_prediction/`)
Serves the Legal Risk Predictor (Open India Law data), one model per court: Delhi High Court (the notebook PoC) and Calcutta High Court (West Bengal). For a case and the user's side, the probability that the final judgement is favourable, unfavourable, or has no clear winner.
- `features.py`: the notebook's feature code, copied verbatim (header cleaning with leakage guards, party type, counsel status, case type, filing year), plus `compose_header` which builds a judgment-style header from form fields.
- `features_calcutta.py`: the same feature columns for Calcutta orders (header cut at the first sentence of order narrative, registry stamps such as `[ALLOWED]` / `DNP` removed, Calcutta counsel and judge parsing, West Bengal public bodies), the Calcutta outcome map and a Calcutta-style `compose_header`.
- `model.py`: `COURTS` registry (`court_of`, per-court features, header composer and disclaimer); `RiskModel` (average of logistic regression and stacked gradient boosting, base-rate recalibrated on Jan–Mar 2024), Risk Score / band / confidence / feature-group ablation drivers, `get_risk_model(court)` lazy per-court cache and `assess_case(court=...)`. The bundle's `court` key says which court it serves.
- Model files: `models/legal_risk_model.joblib` and `models/legal_risk_model_card.json`, written by `scripts/pipelines/risk_predictor/export_risk_model.py` from the notebook's saved model (path overridable with `RISK_MODEL_PATH`). Requires scikit-learn 1.9.x.
- Calcutta model files: `models/legal_risk_model_calcutta.joblib` + `_card.json`, written by `scripts/pipelines/risk_predictor/train_calcutta_model.py` (same recipe and time split; override with `RISK_MODEL_CALCUTTA_PATH`). Reports go to `~/open_india_law/legal_risk_predictor/calcutta/`.
- Held-out test (decisions Apr 2024–2025): Delhi accuracy 50.3%, mean one-vs-rest AUC 0.645 (case-type baseline: 43.2%, 0.616). Calcutta accuracy 63.8%, mean AUC 0.808 (baseline 51.2%, 0.666); contested cases only (no "no one appears" dismissals) 59.0%, 0.757.
