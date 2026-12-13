"""Tests for the Calcutta High Court (West Bengal) risk model and court selection."""

from __future__ import annotations

import unittest

import pandas as pd

from barrister_ai.config import RISK_MODEL_CALCUTTA_PATH, RISK_MODEL_PATH
from barrister_ai.risk_prediction.features import CAT, NUM
from barrister_ai.risk_prediction.features_calcutta import (
    build_features,
    clean_header,
    compose_header,
    counsel_status,
    judge_of,
    outcome_of,
    party_kind,
)

HEADER = ("Sl No.21 Ct. No.15 WPA 12849 of 2025 Tanmoy Das -vs- The State of West Bengal & Ors. "
          "Mr. A. Roy Mr. B. Sen …for the petitioner Ms. C. Dey …for the State")


class TestCalcuttaFeatures(unittest.TestCase):
    def test_clean_header_drops_order_text_stamps_and_digits(self) -> None:
        h = clean_header("[ALLOWED] Partly Allowed DNP " + HEADER + " None appears for the State. Accordingly, "
                         "the writ petition is dismissed for default.")
        for word in ("ALLOW", "DISMISS", "NONE", "ACCORDINGLY", "DEFAULT", "PARTLY", "DNP"):
            self.assertNotIn(word, h)
        self.assertFalse(any(ch.isdigit() for ch in h))
        self.assertIn("TANMOY DAS", h)
        self.assertIn("FOR THE PETITIONER", h)

    def test_clean_header_cuts_at_previous_order_narrative(self) -> None:
        h = clean_header("WPA 1 of 2020 A Vs. The State of West Bengal & Ors. The previous order speaks for "
                         "itself. Today, the writ petition appeared under the heading For Dismissal.")
        self.assertIn("WEST BENGAL & ORS.", h)
        for word in ("PREVIOUS", "SPEAKS", "TODAY", "HEADING", "DISMISSAL"):
            self.assertNotIn(word, h)

    def test_counsel_status(self) -> None:
        self.assertEqual(counsel_status(HEADER, "p"), "counsel")
        self.assertEqual(counsel_status(HEADER, "r"), "counsel")
        self.assertEqual(counsel_status("A Vs. B No one appears on behalf of the petitioner when called", "p"), "none")
        self.assertEqual(counsel_status("A Vs. B None appears on behalf of the parties.", "r"), "none")
        self.assertEqual(counsel_status("A Vs. B Petitioner in person.", "p"), "in_person")
        self.assertEqual(counsel_status("A Vs. B", "p"), "unknown")

    def test_compose_header_round_trips_counsel(self) -> None:
        expected = {"advocate": "counsel", "none": "none", "in_person": "in_person"}
        for p_choice, p_status in expected.items():
            for r_choice, r_status in expected.items():
                h = compose_header("WPA", "SUKDEB BAG", "THE STATE OF WEST BENGAL", p_choice, r_choice, 2024)
                self.assertEqual(counsel_status(h, "p"), p_status, h)
                self.assertEqual(counsel_status(h, "r"), r_status, h)

    def test_compose_header_rejects_unknown_counsel(self) -> None:
        with self.assertRaises(ValueError):
            compose_header("WPA", "A", "B", petitioner_counsel="lawyer")

    def test_judge_of(self) -> None:
        self.assertEqual(judge_of("BEFORE: The Hon'ble JUSTICE MOUSHUMI BHATTACHARYA Date : 15th July"),
                         "MOUSHUMI BHATTACHARYA")
        self.assertEqual(judge_of("Present: The Hon'ble Justice T.S. Sivagnanam And The Hon'ble"), "T.S. SIVAGNANAM")
        self.assertEqual(judge_of("Hon’ble Mr. Justice Md. Nizamuddin W.P.O. No. 244 of 2021"), "MD. NIZAMUDDIN")
        self.assertEqual(judge_of(HEADER), "UNKNOWN")

    def test_party_kind(self) -> None:
        self.assertEqual(party_kind("THE STATE OF WEST BENGAL & ORS."), "STATE")
        self.assertEqual(party_kind("U.O.I & ORS"), "UNION")
        self.assertEqual(party_kind("KOLKATA MUNICIPAL CORPORATION"), "PUBLIC_BODY")
        self.assertEqual(party_kind("M/S CORAL MEDIA"), "COMPANY")
        self.assertEqual(party_kind("TANMOY DAS"), "INDIVIDUAL")

    def test_outcome_map(self) -> None:
        self.assertEqual(outcome_of("ALLOWED"), "WIN")
        self.assertEqual(outcome_of("Partly Allowed"), "WIN")
        self.assertEqual(outcome_of("DISMISSED FOR DEFAULT"), "LOSE")
        self.assertEqual(outcome_of("DISMISSED AS WITHDRAWN"), "NO_CLEAR")
        self.assertIsNone(outcome_of("TRANSFERRED"))
        self.assertIsNone(outcome_of(None))

    def test_build_features(self) -> None:
        row = pd.DataFrame([{
            "title": "WPA/12849/2025 of TANMOY DAS Vs THE STATE OF WEST BENGAL & ORS.",
            "description": HEADER + " With WPA 12850 of 2025", "petitioner": "TANMOY DAS",
            "respondent": "THE STATE OF WEST BENGAL & ORS.", "date_of_registration": "02-06-2025",
        }])
        x = build_features(row).iloc[0]
        for col in CAT + NUM + ["header"]:
            self.assertIn(col, x.index)
        self.assertEqual(x.case_type, "WPA")
        self.assertEqual((x.pet_kind, x.res_kind), ("INDIVIDUAL", "STATE"))
        self.assertEqual((int(x.res_multi), int(x.n_matters), int(x.filing_year)), (1, 2, 2025))


class TestCourtSelection(unittest.TestCase):
    def test_unknown_court_rejected(self) -> None:
        from barrister_ai.risk_prediction.model import court_of

        self.assertEqual(court_of(None).key, "delhi")
        self.assertEqual(court_of("Calcutta").key, "calcutta")
        with self.assertRaises(ValueError):
            court_of("bombay")

    def test_missing_calcutta_model_names_training_script(self) -> None:
        from pathlib import Path

        from barrister_ai.risk_prediction.model import RiskModel, RiskModelNotAvailable

        with self.assertRaises(RiskModelNotAvailable) as ctx:
            RiskModel.from_path(Path("/nonexistent/x.joblib"), court="calcutta")
        self.assertIn("train_calcutta_model.py", str(ctx.exception))

    @unittest.skipUnless(RISK_MODEL_PATH.exists(), "Delhi model not exported")
    def test_delhi_file_refused_as_calcutta(self) -> None:
        from barrister_ai.risk_prediction.model import RiskModel, RiskModelNotAvailable

        with self.assertRaises(RiskModelNotAvailable):
            RiskModel.from_path(RISK_MODEL_PATH, court="calcutta")


@unittest.skipUnless(RISK_MODEL_CALCUTTA_PATH.exists(), "Calcutta model not trained (run train_calcutta_model.py)")
class TestCalcuttaModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from barrister_ai.risk_prediction.model import get_risk_model

        cls.model = get_risk_model("calcutta")

    def test_court_and_disclaimer(self) -> None:
        r = self.model.assess(side="petitioner", case_type="WPA", petitioner="TANMOY DAS",
                              respondent="THE STATE OF WEST BENGAL & ORS.", date_of_registration="02-06-2025")
        self.assertEqual(r["court"], "calcutta")
        self.assertIn("Calcutta High Court", r["disclaimer"])
        self.assertTrue(r["header_composed"])
        self.assertIn("-Vs-", r["header_used"])
        self.assertAlmostEqual(r["p_favourable"] + r["p_unfavourable"] + r["p_no_clear_winner"], 1.0, places=9)
        self.assertEqual(r["model"]["court"], "calcutta")
        self.assertIsNotNone(r["model"]["contested_test_mean_auc"])

    def test_no_counsel_lowers_petitioner_score(self) -> None:
        base = dict(side="petitioner", case_type="WPA", petitioner="TANMOY DAS",
                    respondent="THE STATE OF WEST BENGAL & ORS.", date_of_registration="02-06-2025")
        with_counsel = self.model.assess(**base)["risk_score"]
        without = self.model.assess(**dict(base, petitioner_counsel="none"))["risk_score"]
        self.assertLess(without, with_counsel)

    def test_outcome_words_do_not_change_score(self) -> None:
        kw = dict(side="petitioner", case_type="WPA", petitioner="TANMOY DAS",
                  respondent="THE STATE OF WEST BENGAL & ORS.", date_of_registration="02-06-2025",
                  description=HEADER)
        a = self.model.assess(**kw)["p_favourable"]
        b = self.model.assess(**dict(kw, description="[ALLOWED] " + HEADER + " Allowed. Dismissed."))["p_favourable"]
        self.assertAlmostEqual(a, b, places=9)

    def test_meta(self) -> None:
        meta = self.model.meta()
        self.assertEqual(meta["court"], "calcutta")
        self.assertEqual(meta["case_types"][0]["case_type"], "WPA")
        self.assertEqual({c["key"] for c in meta["courts"]}, {"delhi", "calcutta"})


if __name__ == "__main__":
    unittest.main()
