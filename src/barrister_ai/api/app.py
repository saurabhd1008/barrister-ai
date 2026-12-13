"""FastAPI REST API for Barrister_AI legal query processing.

Query pipeline
--------------
1. Receive ``POST /barristerai/query`` with ``{"queryText": "..."}``
2. Call :func:`~barrister_ai.intent.router.route_query` which:
   a. Runs classical ML intent classification (TF-IDF + Logistic Regression)
   b. Dispatches to the matched specialised agent:
      - ``case_summarisation``  → :class:`~barrister_ai.agents.SummarisationAgent`
      - ``citation_validation`` → :class:`~barrister_ai.agents.CitationValidationAgent`
      - ``precedent_search``    → :class:`~barrister_ai.agents.PrecedentSearchAgent`
3. Return the structured agent response to the caller.

Litigation risk assessment
--------------------------
``POST /barristerai/risk`` scores a Delhi or Calcutta High Court case (``court``, default Delhi) for the
user's side with the Legal Risk Predictor (:mod:`barrister_ai.risk_prediction`);
``GET /barristerai/risk/meta?court=...`` lists that court's case types and model card for the form.

The legacy ``/baristerai/query`` route (typo) is kept for backwards compat.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Literal, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from barrister_ai.config import VERSION
from barrister_ai.query_processing.router import route_query
from barrister_ai.risk_prediction import RiskModelNotAvailable, get_risk_model

QueryProcessor = Callable[[str], dict[str, Any]]

# Backwards-compatible alias: ``barrister_ai.api`` and older tests import this name.
process_query = route_query


class QueryRequest(BaseModel):
    """Request payload for the legal query endpoint."""

    queryText: str


CounselChoice = Literal["advocate", "none", "in_person"]
CourtChoice = Literal["delhi", "calcutta"]


class RiskRequest(BaseModel):
    """Request payload for the litigation risk assessment endpoint."""

    side: Literal["petitioner", "respondent"]
    court: CourtChoice = "delhi"
    caseType: str = Field("", max_length=500)
    petitioner: str = Field("", max_length=500)
    respondent: str = Field("", max_length=500)
    petitionerCounsel: CounselChoice = "advocate"
    respondentCounsel: CounselChoice = "advocate"
    dateOfRegistration: str = Field("", max_length=20)
    description: str = Field("", max_length=10000)


class RiskService(Protocol):
    def assess(self, **kwargs: Any) -> dict[str, Any]: ...
    def meta(self, court: str = "delhi") -> dict[str, Any]: ...


class _DefaultRiskService:
    """Loads each court's risk model on first use, so the API starts even when a model is absent."""

    def assess(self, **kwargs: Any) -> dict[str, Any]:
        court = kwargs.pop("court", None)
        return get_risk_model(court).assess(**kwargs)

    def meta(self, court: str = "delhi") -> dict[str, Any]:
        return get_risk_model(court).meta()


# Filing years outside this range are almost certainly typos, and the model would extrapolate on them.
MIN_FILING_YEAR = 1950


def parse_registration_date(value: str) -> str:
    """Return a filing date as dd-mm-yyyy (the model's format); accepts yyyy-mm-dd or dd-mm-yyyy."""
    value = (value or "").strip()
    if not value:
        return ""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            parsed = datetime.strptime(value, fmt)
        except ValueError:
            continue
        latest = datetime.now().year + 1
        if not MIN_FILING_YEAR <= parsed.year <= latest:
            raise ValueError(
                f"Filing date {value!r} is outside {MIN_FILING_YEAR}-{latest}; check the year."
            )
        return parsed.strftime("%d-%m-%Y")
    raise ValueError(f"Filing date {value!r} is not a valid date (use dd-mm-yyyy or yyyy-mm-dd).")


def create_api_app(
    query_processor: QueryProcessor | None = None,
    risk_service: RiskService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI REST API application.

    Parameters
    ----------
    query_processor:
        Optional override callable ``(query: str) -> dict``.  Defaults to
        :func:`~barrister_ai.intent.router.route_query`.
    risk_service:
        Optional object with ``assess(**kwargs) -> dict`` (``court`` among the kwargs) and
        ``meta(court) -> dict``.  Defaults to the exported per-court risk models, loaded lazily.
    """
    processor = query_processor or route_query
    risk = risk_service or _DefaultRiskService()
    application = FastAPI(title="Barrister_AI API", version=VERSION)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/baristerai/query")
    @application.post("/barristerai/query", include_in_schema=False)
    def query_endpoint(payload: QueryRequest) -> dict[str, Any]:
        """Accept a natural-language legal query, classify its intent and
        route it to the appropriate specialised agent.

        Returns the agent's structured response including:
        - ``intent``      – detected intent label
        - ``confidence``  – classifier confidence score
        - ``agent``       – name of the agent that handled the request
        - ``answer``      – human-readable response
        - additional agent-specific fields (``cases``, ``validation``, ``precedents``)
        """
        print("/barristerai/query")
        print(f"Query test = {payload.queryText}")
        cleaned = payload.queryText.strip()

        if not cleaned:
            raise HTTPException(
                status_code=400,
                detail="Field 'queryText' is required and must be a non-empty string.",
            )
        try:
            return processor(cleaned)
        except Exception as exc:
            print(f"Exeption in /barristerai/query === {exc}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process query: {exc}",
            ) from exc

    @application.post("/barristerai/risk")
    @application.post("/baristerai/risk", include_in_schema=False)
    def risk_endpoint(payload: RiskRequest) -> dict[str, Any]:
        """Score a case for the user's side: Risk Score (0-100 = chance of a favourable judgement),
        band, confidence, outcome probabilities and the inputs that drove the score."""
        if not any(v.strip() for v in (payload.caseType, payload.petitioner, payload.respondent, payload.description)):
            raise HTTPException(
                status_code=400,
                detail="Provide at least a case type, a party, or the case header.",
            )
        try:
            filed = parse_registration_date(payload.dateOfRegistration)
            return risk.assess(
                court=payload.court,
                side=payload.side,
                case_type=payload.caseType.strip(),
                petitioner=payload.petitioner.strip(),
                respondent=payload.respondent.strip(),
                date_of_registration=filed,
                description=payload.description.strip(),
                petitioner_counsel=payload.petitionerCounsel,
                respondent_counsel=payload.respondentCounsel,
            )
        except RiskModelNotAvailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get("/barristerai/risk/meta")
    def risk_meta(court: CourtChoice = "delhi") -> dict[str, Any]:
        """Case types (most common first), choices and model card for the chosen court's risk form."""
        try:
            return risk.meta(court)
        except RiskModelNotAvailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return application


app = create_api_app()


def serve_api(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the Barrister_AI REST API server with Uvicorn."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    serve_api()
