"""Unit tests for the risk assessment routes of barrister_ai.api."""

from __future__ import annotations

import unittest
from typing import Any

from fastapi.testclient import TestClient

from barrister_ai.api import create_api_app
from barrister_ai.api.app import parse_registration_date
from barrister_ai.config import RISK_MODEL_PATH
from barrister_ai.risk_prediction import RiskModelNotAvailable


class StubRiskService:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.meta_courts: list[str] = []
        self.error = error

    def assess(self, **kwargs: Any) -> dict[str, Any]:
        if self.error:
            raise self.error
        self.calls.append(kwargs)
        return {"risk_score": 50}

    def meta(self, court: str = "delhi") -> dict[str, Any]:
        self.meta_courts.append(court)
        return {"case_types": [{"case_type": "W.P.(C)", "n": 1}]}


BAIL_BODY = {
    "side": "petitioner",
    "caseType": "BAIL APPLN.",
    "petitioner": "RAHUL KUMAR",
    "respondent": "STATE (GOVT. OF NCT OF DELHI)",
    "petitionerCounsel": "advocate",
    "respondentCounsel": "advocate",
    "dateOfRegistration": "2025-03-15",
}


class TestParseRegistrationDate(unittest.TestCase):
    def test_accepts_iso_and_indian_formats(self) -> None:
        self.assertEqual(parse_registration_date("2025-03-15"), "15-03-2025")
        self.assertEqual(parse_registration_date("15-03-2025"), "15-03-2025")
        self.assertEqual(parse_registration_date("  "), "")

    def test_rejects_implausible_filing_years(self) -> None:
        # a typo like 2205 silently moved the notebook's bail example from 14 to 9 and changed its band
        next_year = __import__("datetime").date.today().year + 1
        self.assertEqual(parse_registration_date(f"01-01-{next_year}"), f"01-01-{next_year}")
        for bad in ("15-03-2205", "15-03-1905", f"01-01-{next_year + 1}"):
            with self.assertRaises(ValueError, msg=bad):
                parse_registration_date(bad)

    def test_rejects_invalid_dates(self) -> None:
        for bad in ("31-02-2025", "tomorrow", "2025/03/15"):
            with self.assertRaises(ValueError, msg=bad):
                parse_registration_date(bad)


class TestRiskRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.service = StubRiskService()
        self.client = TestClient(create_api_app(risk_service=self.service))

    def test_risk_endpoint_passes_snake_case_kwargs(self) -> None:
        resp = self.client.post("/barristerai/risk", json=BAIL_BODY)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json(), {"risk_score": 50})
        call = self.service.calls[0]
        self.assertEqual(call["case_type"], "BAIL APPLN.")
        self.assertEqual(call["petitioner_counsel"], "advocate")
        self.assertEqual(call["date_of_registration"], "15-03-2025")
        self.assertEqual(call["side"], "petitioner")
        self.assertEqual(call["description"], "")
        self.assertEqual(call["court"], "delhi")

    def test_risk_endpoint_passes_court(self) -> None:
        resp = self.client.post("/barristerai/risk", json=dict(BAIL_BODY, court="calcutta"))
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(self.service.calls[0]["court"], "calcutta")
        self.assertEqual(self.client.post("/barristerai/risk", json=dict(BAIL_BODY, court="bombay")).status_code, 422)

    def test_risk_meta_takes_court(self) -> None:
        self.assertEqual(self.client.get("/barristerai/risk/meta?court=calcutta").status_code, 200)
        self.assertEqual(self.service.meta_courts, ["calcutta"])
        self.assertEqual(self.client.get("/barristerai/risk/meta?court=bombay").status_code, 422)

    def test_risk_alias_route(self) -> None:
        self.assertEqual(self.client.post("/baristerai/risk", json=BAIL_BODY).status_code, 200)

    def test_risk_rejects_empty_request(self) -> None:
        resp = self.client.post("/barristerai/risk", json={"side": "petitioner", "caseType": "  "})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Provide at least", resp.json()["detail"])

    def test_risk_rejects_bad_date(self) -> None:
        for bad in ("31-02-2025", "tomorrow"):
            resp = self.client.post("/barristerai/risk", json=dict(BAIL_BODY, dateOfRegistration=bad))
            self.assertEqual(resp.status_code, 400, bad)
            self.assertIn("date", resp.json()["detail"].lower())

    def test_risk_rejects_bad_side_and_counsel(self) -> None:
        self.assertEqual(self.client.post("/barristerai/risk", json=dict(BAIL_BODY, side="judge")).status_code, 422)
        self.assertEqual(
            self.client.post("/barristerai/risk", json=dict(BAIL_BODY, petitionerCounsel="lawyer")).status_code, 422
        )

    def test_risk_rejects_oversized_description(self) -> None:
        resp = self.client.post("/barristerai/risk", json=dict(BAIL_BODY, description="A" * 10001))
        self.assertEqual(resp.status_code, 422)

    def test_risk_meta_route(self) -> None:
        resp = self.client.get("/barristerai/risk/meta")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["case_types"][0]["case_type"], "W.P.(C)")

    def test_risk_model_missing_returns_503(self) -> None:
        client = TestClient(create_api_app(
            risk_service=StubRiskService(RiskModelNotAvailable("run export_risk_model.py"))
        ))
        resp = client.post("/barristerai/risk", json=BAIL_BODY)
        self.assertEqual(resp.status_code, 503)
        self.assertIn("export_risk_model.py", resp.json()["detail"])

    def test_risk_value_error_returns_400(self) -> None:
        client = TestClient(create_api_app(risk_service=StubRiskService(ValueError("bad input"))))
        resp = client.post("/barristerai/risk", json=BAIL_BODY)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("bad input", resp.json()["detail"])

    def test_cors_preflight_on_risk_route(self) -> None:
        resp = self.client.options("/barristerai/risk", headers={
            "Origin": "http://127.0.0.1:8080", "Access-Control-Request-Method": "POST",
        })
        self.assertEqual(resp.status_code, 200)


@unittest.skipUnless(RISK_MODEL_PATH.exists(), "risk model not exported")
class TestRiskEndToEnd(unittest.TestCase):
    def test_risk_end_to_end_with_real_model(self) -> None:
        client = TestClient(create_api_app())
        body = dict(
            BAIL_BODY,
            description="IN THE HIGH COURT OF DELHI AT NEW DELHI + BAIL APPLN. 1234/2025 RAHUL KUMAR ..... "
                        "Petitioner Through: Mr. A. Sharma, Advocate versus STATE (GOVT. OF NCT OF DELHI) ..... "
                        "Respondent Through: Mr. B. Singh, APP for the State",
        )
        resp = client.post("/barristerai/risk", json=body)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["risk_score"], 14)
        meta = client.get("/barristerai/risk/meta").json()
        self.assertGreater(len(meta["case_types"]), 50)


if __name__ == "__main__":
    unittest.main()
