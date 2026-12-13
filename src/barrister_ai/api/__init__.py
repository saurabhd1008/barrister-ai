"""REST API package for Barrister_AI."""

from barrister_ai.api.app import (
    QueryRequest,
    RiskRequest,
    app,
    create_api_app,
    process_query,
    serve_api,
)

__all__ = [
    "QueryRequest",
    "RiskRequest",
    "app",
    "create_api_app",
    "process_query",
    "serve_api",
]
