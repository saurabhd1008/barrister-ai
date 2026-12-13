# Barrister-AI

Barrister-AI is a modular AI legal engineering platform providing:
1. **Citation Validation** (`barrister_ai.citation_validation`) — regex-based citation parsing, PostgreSQL Act/Section corpus lookup, Qdrant semantic Act search, India Code ingestion, and LLM-grounded verification.
2. **Legal Precedent Retrieval** (`barrister_ai.retrieval`) — TF-IDF and cosine-similarity search across legal cases.
3. **Query Classification** (`barrister_ai.classification`) — SBERT + linear classifier for legal case-type routing.
4. **REST API** (`barrister_ai.api`) — FastAPI backend service exposing `POST /baristerai/query`.
5. **Web UI** (`barrister_ai.ui`) — lightweight frontend query interface.
6. **Litigation Risk Prediction** (`barrister_ai.risk_prediction`) — Risk Score (chance of a favourable Delhi or Calcutta High Court judgement) with band, confidence and drivers; REST `POST /barristerai/risk` (`court`: `delhi` | `calcutta`) and a Risk Assessment page at `/risk` with a court selector.

## Project Structure

```text
barrister-ai/
├── pyproject.toml
├── requirements.txt
├── src/
│   └── barrister_ai/
│       ├── config.py                     # Centralized paths & env-based settings
│       ├── main.py                       # Unified CLI entry point
│       ├── citation_validation/          # Citation validation engine
│       │   ├── parser.py                 # Regex citation extraction
│       │   ├── validator.py              # Validation orchestrator
│       │   ├── llm_client.py             # Local/OpenAI-compatible LLM client
│       │   ├── db/                       # SQLAlchemy models, repository, SQL DDL
│       │   ├── vector_store/             # Qdrant indexing & search
│       │   └── ingestion/                # PostgreSQL loader & India Code scraper
│       ├── retrieval/                    # TF-IDF precedent search
│       ├── classification/               # Case-type query classifier
│       ├── risk_prediction/              # Litigation risk predictor (features + model)
│       ├── api/                          # FastAPI REST API service
│       └── ui/                           # Static HTML UI & server
├── scripts/
│   ├── setup/                            # Project & knowledge base setup scripts
│   └── pipelines/                        # Dataset, search, & hardening pipelines
├── data/
│   ├── knowledge_base/                   # Acts, courts, domains, templates, generated cases
│   ├── precedents/                       # Hardened pairwise precedent datasets
│   ├── exports/                          # Exported CSV datasets
│   ├── acts/                             # Statutory Act CSVs & downloaded PDFs
│   └── qdrant_storage/                   # Local Qdrant persistence
├── notebooks/                            # Jupyter & experimental Colab notebooks
├── tests/                                # Unit test suite
├── docs/                                 # Architecture & project documentation
├── reports/                              # Validation & evaluation reports
├── models/                               # Saved model checkpoints
└── logs/                                 # Runtime logs
```

## Quick Start

```bash
# Run CLI info
PYTHONPATH=src python -m barrister_ai.main info

# Parse a legal citation
PYTHONPATH=src python -m barrister_ai.main parse-citation "Section 138 of the Negotiable Instruments Act, 1881"

# Search legal precedents
PYTHONPATH=src python -m barrister_ai.main search "cheque dishonoured insufficient funds"

# Litigation risk: score a case for one side (model in models/legal_risk_model.joblib)
PYTHONPATH=src python -m barrister_ai.main assess-risk --side petitioner \
  --case-type "BAIL APPLN." --petitioner "RAHUL KUMAR" --respondent "STATE (GOVT. OF NCT OF DELHI)" --filed 15-03-2025

# Same for a Calcutta High Court (West Bengal) case (model in models/legal_risk_model_calcutta.joblib)
PYTHONPATH=src python -m barrister_ai.main assess-risk --court calcutta --side petitioner \
  --case-type WPA --petitioner "TANMOY DAS" --respondent "THE STATE OF WEST BENGAL & ORS." --filed 02-06-2025

# Serve the REST API (port 8000)
python -m barrister_ai.main serve-api --port 8000

# Serve the Web UI (port 8080); Risk Assessment page at http://127.0.0.1:8080/risk
python -m barrister_ai.main serve-ui --port 8080

# Re-export the risk model from the notebook (only when the notebook model changes; notebook environment)
python scripts/pipelines/risk_predictor/export_risk_model.py

# Retrain the Calcutta High Court risk model from Open India Law data (notebook environment, ~3 min)
/opt/anaconda3/bin/python scripts/pipelines/risk_predictor/train_calcutta_model.py

# Run unit tests
PYTHONPATH=src python -m unittest discover -s tests -v
```
