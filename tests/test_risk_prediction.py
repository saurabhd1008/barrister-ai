"""Unit tests for barrister_ai.risk_prediction (litigation risk predictor)."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from barrister_ai.config import RISK_MODEL_PATH

from barrister_ai.risk_prediction.features import (
    CAT,
    NUM,
    build_features,
    case_type_of,
    clean_header,
    compose_header,
    counsel_status,
    party_kind,
)


class TestFeatures(unittest.TestCase):
    def test_clean_header_strips_outcome_words_and_digits(self) -> None:
        header = clean_header(
            "X ..... Petitioner Through: Mr A versus STATE ..... Respondent "
            "Through: APP DISMISSED 12/2024"
        )
        self.assertNotIn("DISMISS", header)
        self.assertFalse(any(ch.isdigit() for ch in header))

    def test_counsel_status(self) -> None:
        self.assertEqual(
            counsel_status("A ..... Petitioner Through: None versus B", "p"), "none"
        )
        self.assertEqual(counsel_status("A Petitioner in person versus B", "p"), "in_person")
        self.assertEqual(counsel_status("no party markers here", "p"), "unknown")

    def test_party_kind(self) -> None:
        self.assertEqual(party_kind("STATE (GOVT. OF NCT OF DELHI)"), "STATE")
        self.assertEqual(party_kind("UNION OF INDIA & ORS."), "UNION")
        self.assertEqual(party_kind("ACME INFRA PVT. LTD."), "COMPANY")
        self.assertEqual(party_kind(""), "UNKNOWN")
        self.assertEqual(party_kind("RAHUL KUMAR"), "INDIVIDUAL")

    def test_case_type_normalises_case_and_number(self) -> None:
        self.assertEqual(case_type_of("bail appln. 12/2025"), case_type_of("BAIL APPLN."))
        self.assertEqual(case_type_of("W.P.(C) 5678/2024"), "W.P.(C)")
        self.assertEqual(case_type_of(""), "UNKNOWN")

    def test_compose_header_round_trips_counsel(self) -> None:
        expected = {"advocate": "counsel", "none": "none", "in_person": "in_person"}
        for p_choice, p_status in expected.items():
            for r_choice, r_status in expected.items():
                header = compose_header(
                    "W.P.(C)", "ACME INFRA PVT. LTD.", "UNION OF INDIA",
                    petitioner_counsel=p_choice, respondent_counsel=r_choice,
                    filing_year=2024,
                )
                self.assertEqual(counsel_status(header, "p"), p_status, header)
                self.assertEqual(counsel_status(header, "r"), r_status, header)

    def test_compose_header_rejects_unknown_counsel(self) -> None:
        with self.assertRaises(ValueError):
            compose_header("W.P.(C)", "A", "B", petitioner_counsel="lawyer")

    def test_compose_header_counts_one_matter(self) -> None:
        row = pd.DataFrame([{
            "title": "BAIL APPLN.", "petitioner": "RAHUL KUMAR", "respondent": "STATE",
            "date_of_registration": "15-03-2025",
            "description": compose_header("BAIL APPLN.", "RAHUL KUMAR", "STATE", filing_year=2025),
        }])
        self.assertEqual(int(build_features(row).iloc[0]["n_matters"]), 1)

    def test_build_features_columns(self) -> None:
        row = pd.DataFrame([{
            "title": "BAIL APPLN.", "description": "", "petitioner": "RAHUL KUMAR",
            "respondent": "STATE", "date_of_registration": "15-03-2025",
        }])
        X = build_features(row)
        for col in CAT + NUM + ["header"]:
            self.assertIn(col, X.columns)
        self.assertEqual(int(X.iloc[0]["filing_year"]), 2025)
        self.assertEqual(int(X.iloc[0]["header_missing"]), 1)


# Worked examples from legal_risk_predictor_poc.ipynb, cells 31-32 (inputs verbatim).
BAIL_WITH_COUNSEL = dict(
    description="IN THE HIGH COURT OF DELHI AT NEW DELHI + BAIL APPLN. 1234/2025 RAHUL KUMAR ..... Petitioner "
                "Through: Mr. A. Sharma, Advocate versus STATE (GOVT. OF NCT OF DELHI) ..... Respondent "
                "Through: Mr. B. Singh, APP for the State",
    case_type="BAIL APPLN.", petitioner="RAHUL KUMAR", respondent="STATE (GOVT. OF NCT OF DELHI)",
    date_of_registration="15-03-2025", side="petitioner",
)
BAIL_NO_COUNSEL = dict(
    BAIL_WITH_COUNSEL,
    description="IN THE HIGH COURT OF DELHI AT NEW DELHI + BAIL APPLN. 1234/2025 RAHUL KUMAR ..... Petitioner "
                "Through: None versus STATE (GOVT. OF NCT OF DELHI) ..... Respondent Through: Mr. B. Singh, APP for the State",
)
WRIT_RESPONDENT = dict(
    description="IN THE HIGH COURT OF DELHI AT NEW DELHI + W.P.(C) 5678/2024 ACME INFRA PVT. LTD. ..... Petitioner "
                "Through: Mr. C. Mehta, Sr. Advocate versus UNION OF INDIA & ORS. ..... Respondents Through: Mr. D. Rao, CGSC",
    case_type="W.P.(C)", petitioner="ACME INFRA PVT. LTD.", respondent="UNION OF INDIA & ORS.",
    date_of_registration="02-08-2024", side="respondent",
)


@unittest.skipUnless(RISK_MODEL_PATH.exists(), "risk model not exported (run export_risk_model.py)")
class TestRiskModelParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from barrister_ai.risk_prediction.model import get_risk_model

        cls.model = get_risk_model()

    def test_notebook_example_b_bail_with_counsel(self) -> None:
        r = self.model.assess(**BAIL_WITH_COUNSEL)
        self.assertEqual(r["risk_score"], 14)
        self.assertEqual(r["band"], "Unfavourable")
        self.assertEqual(r["confidence"], "High")
        self.assertEqual(r["drivers"][0]["feature"], "case description text")
        self.assertAlmostEqual(r["drivers"][0]["points"], -10.0, delta=0.2)
        self.assertEqual(r["header_composed"], False)

    def test_notebook_example_c_bail_no_counsel(self) -> None:
        r = self.model.assess(**BAIL_NO_COUNSEL)
        self.assertEqual(r["risk_score"], 4)
        self.assertEqual(r["band"], "Strongly unfavourable")

    def test_notebook_example_d_writ_respondent(self) -> None:
        r = self.model.assess(**WRIT_RESPONDENT)
        self.assertEqual(r["risk_score"], 37)
        self.assertEqual(r["band"], "Balanced / uncertain")
        self.assertAlmostEqual(r["conditional_win_rate"], 0.67, delta=0.01)
        self.assertEqual(r["decisiveness"], 55)

    def test_probabilities_sum_to_one(self) -> None:
        r = self.model.assess(**WRIT_RESPONDENT)
        total = r["p_favourable"] + r["p_unfavourable"] + r["p_no_clear_winner"]
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_outcome_words_do_not_change_score(self) -> None:
        base = self.model.assess(**BAIL_WITH_COUNSEL)
        noisy = self.model.assess(**dict(BAIL_WITH_COUNSEL,
                                         description=BAIL_WITH_COUNSEL["description"] + " DISMISSED ALLOWED"))
        self.assertAlmostEqual(base["p_favourable"], noisy["p_favourable"], places=9)

    def test_composed_header_used_when_description_blank(self) -> None:
        r = self.model.assess(**dict(BAIL_WITH_COUNSEL, description="", petitioner_counsel="none"))
        self.assertTrue(r["header_composed"])
        self.assertIn("Petitioner Through", r["header_used"])
        self.assertEqual(r["features_used"]["pet_counsel"], "none")

    def test_result_carries_disclaimer_and_model_card(self) -> None:
        r = self.model.assess(**BAIL_WITH_COUNSEL)
        self.assertIn("Not legal advice", r["disclaimer"])
        self.assertAlmostEqual(r["model"]["test_accuracy"], 0.503, places=3)
        self.assertAlmostEqual(r["model"]["test_mean_auc"], 0.645, places=3)

    def test_rare_case_type_lowers_confidence(self) -> None:
        r = self.model.assess(**dict(WRIT_RESPONDENT, case_type="ZZZ.UNSEEN"))
        self.assertNotEqual(r["confidence"], "High")
        self.assertTrue(any("ZZZ.UNSEEN" in note for note in r["confidence_notes"]))

    def test_invalid_side_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.model.assess(**dict(BAIL_WITH_COUNSEL, side="judge"))

    def test_meta_lists_case_types(self) -> None:
        meta = self.model.meta()
        self.assertEqual(meta["case_types"][0]["case_type"], "W.P.(C)")
        self.assertEqual(meta["sides"], ["petitioner", "respondent"])


class TestRiskModelMissing(unittest.TestCase):
    def test_missing_model_raises_clear_error(self) -> None:
        from barrister_ai.risk_prediction.model import RiskModel, RiskModelNotAvailable

        with self.assertRaises(RiskModelNotAvailable) as ctx:
            RiskModel.from_path(Path("/nonexistent/legal_risk_model.joblib"))
        self.assertIn("export_risk_model.py", str(ctx.exception))


class TestCLI(unittest.TestCase):
    def test_cli_assess_risk_prints_json(self) -> None:
        import io
        import json
        from contextlib import redirect_stdout
        from unittest.mock import patch

        from barrister_ai import main as cli

        with patch.object(cli, "assess_case", return_value={"risk_score": 14}) as mock_assess:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = cli.main(["assess-risk", "--side", "petitioner", "--case-type", "BAIL APPLN.",
                                 "--petitioner-counsel", "none", "--filed", "2025-03-15"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["risk_score"], 14)
        kwargs = mock_assess.call_args.kwargs
        self.assertEqual(kwargs["case_type"], "BAIL APPLN.")
        self.assertEqual(kwargs["petitioner_counsel"], "none")
        self.assertEqual(kwargs["date_of_registration"], "15-03-2025")

    def test_cli_assess_risk_rejects_bad_date(self) -> None:
        from barrister_ai import main as cli

        with self.assertRaises(SystemExit):
            cli.main(["assess-risk", "--side", "petitioner", "--case-type", "W.P.(C)", "--filed", "31-02-2025"])


if __name__ == "__main__":
    unittest.main()
