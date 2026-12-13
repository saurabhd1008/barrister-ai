"""Litigation risk model: loads the exported bundle and reproduces the notebook's ``assess_case()``.

One model per court (``COURTS``): Delhi High Court (the notebook model) and Calcutta High Court (West
Bengal, ``train_calcutta_model.py``). Both use the same recipe and inputs; only the feature parsing of the
judgment header differs (``features.py`` / ``features_calcutta.py``). The bundle names its court.

Prediction (notebook sections 6-10):

1. ``build_features`` on the case inputs (``features.py``, verbatim notebook code).
2. Model 1: logistic regression on [TF-IDF header | one-hot categoricals | scaled numerics].
3. Model 2: gradient boosting on [categorical codes | numerics | text-only LR probabilities].
4. Average of 1 and 2, then base-rate recalibration ``P * exp(bias)`` (fitted on Jan-Mar 2024).
5. Risk Score, band, confidence and feature-group ablation drivers for the user's side.
"""

from __future__ import annotations

import json
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse

from barrister_ai.config import RISK_MODEL_PATHS
from barrister_ai.risk_prediction import features_calcutta
from barrister_ai.risk_prediction.features import (
    CAT,
    COUNSEL_CHOICES,
    NUM,
    build_features,
    compose_header,
)

CLASSES = ["WIN", "LOSE", "NO_CLEAR"]
SIDES = ("petitioner", "respondent")
DISCLAIMER = (
    "Statistical estimate from past Delhi High Court decisions. Not legal advice: it does not read the "
    "merits, facts or law of your case."
)
EXPORT_HINT = (
    "Run `python scripts/pipelines/risk_predictor/export_risk_model.py` in the notebook environment "
    "to create it, or set RISK_MODEL_PATH."
)


@dataclass(frozen=True)
class Court:
    """A court with its own trained model and header format."""

    key: str
    name: str
    build_features: Callable[[pd.DataFrame], pd.DataFrame]
    compose_header: Callable[..., str]
    disclaimer: str
    hint: str


COURTS: dict[str, Court] = {
    "delhi": Court("delhi", "Delhi High Court", build_features, compose_header, DISCLAIMER, EXPORT_HINT),
    "calcutta": Court(
        "calcutta", "Calcutta High Court (West Bengal)",
        features_calcutta.build_features, features_calcutta.compose_header,
        "Statistical estimate from past Calcutta High Court decisions. Not legal advice: it does not read "
        "the merits, facts or law of your case.",
        "Run `python scripts/pipelines/risk_predictor/train_calcutta_model.py` in the notebook environment "
        "to create it, or set RISK_MODEL_CALCUTTA_PATH.",
    ),
}
DEFAULT_COURT = "delhi"


def court_of(key: str | None) -> Court:
    key = (key or DEFAULT_COURT).strip().lower()
    if key not in COURTS:
        raise ValueError(f"court must be one of {tuple(COURTS)}, got {key!r}")
    return COURTS[key]

# Notebook cell 24: evaluated in order; f/u/n = P(favourable), P(unfavourable), P(no clear winner).
BAND_RULES = [
    ("Strongly favourable",    lambda f, u, n: f >= 0.55),
    ("Favourable",             lambda f, u, n: f >= 0.40 and f - u >= 0.10),
    ("No clear winner likely", lambda f, u, n: n >= 0.50),
    ("Strongly unfavourable",  lambda f, u, n: u >= 0.55),
    ("Unfavourable",           lambda f, u, n: u >= 0.40 and u - f >= 0.10),
    ("Balanced / uncertain",   lambda f, u, n: True),
]
RARE_CASE_TYPE = 300  # fewer training cases than this lowers confidence

# Notebook cell 27: each group is set to its neutral / unknown value to measure its effect.
NEUTRAL: dict[str, dict[str, Any]] = {
    "case type": {"case_type": "UNKNOWN"},
    "petitioner type": {"pet_kind": "UNKNOWN"},
    "respondent type": {"res_kind": "UNKNOWN"},
    "petitioner counsel": {"pet_counsel": "unknown"},
    "respondent counsel": {"res_counsel": "unknown"},
    "judge": {"judge": "UNKNOWN"},
    "case description text": {"header": ""},
    "filing year": {"filing_year": np.nan},
    "number of parties / matters": {"pet_multi": 0, "res_multi": 0, "n_matters": 0},
}


class RiskModelNotAvailable(RuntimeError):
    """The exported risk model bundle could not be found or loaded."""


def band(f: float, u: float, n: float) -> str:
    return next(name for name, rule in BAND_RULES if rule(f, u, n))


def _ordered(model: Any, P: np.ndarray) -> np.ndarray:
    """Reorder ``predict_proba`` columns to CLASSES."""
    return P[:, [list(model.classes_).index(c) for c in CLASSES]]


class RiskModel:
    """The notebook's selected model (average of LR and stacked GB, recalibrated)."""

    def __init__(self, bundle: dict[str, Any], card: dict[str, Any] | None = None) -> None:
        self.b = bundle
        self.card = card or {}
        self.court = court_of(bundle.get("court", DEFAULT_COURT))
        self.bias = np.asarray(bundle["bias"], dtype=float)
        self.support: dict[str, int] = bundle["case_type_support"]
        trained_with = bundle.get("versions", {}).get("sklearn")
        if trained_with and trained_with.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            warnings.warn(
                f"Risk model was exported with scikit-learn {trained_with}; running {sklearn.__version__}. "
                "Predictions may differ from the notebook.",
                RuntimeWarning,
                stacklevel=2,
            )

    @classmethod
    def from_path(
        cls, path: Path | None = None, card_path: Path | None = None, court: str | None = None
    ) -> "RiskModel":
        expected = court_of(court)
        path = Path(path or RISK_MODEL_PATHS[expected.key])
        if not path.exists():
            raise RiskModelNotAvailable(f"{expected.name} risk model not found at {path}. {expected.hint}")
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # noqa: BLE001 - surface any unpickling failure the same way
            raise RiskModelNotAvailable(
                f"Risk model at {path} could not be loaded ({exc}). {expected.hint}"
            ) from exc
        if court is not None and bundle.get("court", DEFAULT_COURT) != expected.key:
            raise RiskModelNotAvailable(
                f"Risk model at {path} is for {bundle.get('court', DEFAULT_COURT)!r}, not {expected.key!r}."
            )
        card_path = Path(card_path or path.with_name(f"{path.stem}_card.json"))
        card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else None
        return cls(bundle, card)

    # ---- notebook Prep, on the exported fitted objects -------------------------------------------
    def _cats(self, X: pd.DataFrame) -> pd.DataFrame:
        C = X[CAT].copy()
        for c, keep in self.b["top"].items():
            C[c] = C[c].where(C[c].isin(keep), "OTHER")
        return C

    def _nums(self, X: pd.DataFrame) -> pd.DataFrame:
        N = X[NUM].astype(float).copy()
        N["filing_year"] = N["filing_year"].fillna(self.b["year_fill"])
        return N

    def _text(self, X: pd.DataFrame):
        return self.b["tfidf"].transform(X["header"])

    def _linear(self, X: pd.DataFrame):
        return sparse.hstack([
            self._text(X),
            self.b["ohe"].transform(self._cats(X)),
            sparse.csr_matrix(self.b["scaler"].transform(self._nums(X))),
        ]).tocsr()

    def _tree(self, X: pd.DataFrame) -> pd.DataFrame:
        C = self._cats(X)
        levels = self.b["cat_levels"]
        T = pd.DataFrame({c: pd.Categorical(C[c], categories=levels[c]).codes for c in CAT}, index=X.index)
        T = pd.concat([T, self._nums(X)], axis=1)
        text_lr = self.b["text_lr"]
        P = _ordered(text_lr, text_lr.predict_proba(self._text(X)))
        for i, c in enumerate(CLASSES):
            T[f"text_p_{c}"] = P[:, i]
        return T

    # ---- prediction ------------------------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Recalibrated probabilities, columns WIN, LOSE, NO_CLEAR (notebook ``predict_proba_feats``)."""
        lr, gb = self.b["lr_model"], self.b["gb_model"]
        P_l = _ordered(lr, lr.predict_proba(self._linear(X)))
        P_g = _ordered(gb, gb.predict_proba(self._tree(X)))
        P = {"lr": P_l, "gb": P_g, "avg": (P_l + P_g) / 2}[self.b["best"]]
        Q = P * np.exp(self.bias)
        return Q / Q.sum(1, keepdims=True)

    def explain(self, X: pd.DataFrame, side: str) -> list[dict[str, Any]]:
        """Points of Risk Score each input group adds, largest effect first (notebook ``explain``)."""
        fi = 0 if side == "petitioner" else 1
        base = self.predict_proba(X)[0, fi]
        variants = []
        for repl in NEUTRAL.values():
            v = X.copy()
            for k, val in repl.items():
                v[k] = val
            variants.append(v)
        P = self.predict_proba(pd.concat(variants))[:, fi]
        drivers = [{"feature": g, "points": round(float(100 * (base - p)), 1)} for g, p in zip(NEUTRAL, P)]
        return sorted(drivers, key=lambda d: abs(d["points"]), reverse=True)

    def confidence(self, row: pd.Series) -> tuple[str, list[str]]:
        issues = []
        if row.header_missing:
            issues.append("no case description")
        s = self.support.get(row.case_type, 0)
        if s < RARE_CASE_TYPE:
            issues.append(f"case type '{row.case_type}' has only {s} training cases")
        if row.pet_counsel == "unknown" and row.res_counsel == "unknown":
            issues.append("counsel status not found")
        return ("High" if not issues else "Medium" if len(issues) == 1 else "Low"), issues

    def model_info(self) -> dict[str, Any]:
        m = self.card.get("test_metrics", {})
        info = {
            "name": self.card.get("name", "Litigation Risk Predictor"),
            "court": self.court.key,
            "court_name": self.court.name,
            "trained_on": self.b.get("trained_on", ""),
            "test_split": m.get("split"),
            "test_accuracy": m.get("accuracy"),
            "test_mean_auc": m.get("mean_auc"),
        }
        contested = self.card.get("test_metrics_contested")
        if contested:  # Calcutta: excluding "no one appears" default dismissals
            info["contested_test_accuracy"] = contested.get("accuracy")
            info["contested_test_mean_auc"] = contested.get("mean_auc")
        return info

    def assess(
        self,
        *,
        side: str,
        case_type: str = "",
        petitioner: str = "",
        respondent: str = "",
        date_of_registration: str = "",
        description: str = "",
        petitioner_counsel: str = "advocate",
        respondent_counsel: str = "advocate",
    ) -> dict[str, Any]:
        """Risk report for one case (notebook ``assess_case``). ``date_of_registration`` is dd-mm-yyyy."""
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        composed = not (description or "").strip()
        if composed:
            filed = pd.to_datetime(date_of_registration, format="%d-%m-%Y", errors="coerce")
            description = self.court.compose_header(
                case_type, petitioner, respondent, petitioner_counsel, respondent_counsel,
                filing_year=None if pd.isna(filed) else int(filed.year),
            )
        row = pd.DataFrame([{
            "title": case_type, "description": description, "petitioner": petitioner,
            "respondent": respondent, "date_of_registration": date_of_registration,
        }])
        X = self.court.build_features(row)
        x = X.iloc[0]
        pw, pl, pn = (float(p) for p in self.predict_proba(X)[0])
        f, u = (pw, pl) if side == "petitioner" else (pl, pw)
        level, notes = self.confidence(x)
        return {
            "side": side,
            "risk_score": int(round(100 * f)),
            "p_favourable": f,
            "p_unfavourable": u,
            "p_no_clear_winner": pn,
            "decisiveness": int(round(100 * (1 - pn))),
            "conditional_win_rate": f / (f + u),
            "band": band(f, u, pn),
            "confidence": level,
            "confidence_notes": notes,
            "drivers": self.explain(X, side),
            "features_used": {
                "case_type": x.case_type, "pet_kind": x.pet_kind, "res_kind": x.res_kind,
                "pet_counsel": x.pet_counsel, "res_counsel": x.res_counsel, "judge": x.judge,
                "filing_year": None if pd.isna(x.filing_year) else int(x.filing_year),
            },
            "header_used": " ".join(description.split()),
            "header_composed": composed,
            "court": self.court.key,
            "model": self.model_info(),
            "disclaimer": self.court.disclaimer,
        }

    def meta(self) -> dict[str, Any]:
        """What the form needs: case types (most common first), choices, bands and model card."""
        case_types = self.card.get("case_types") or [
            {"case_type": k, "n": v} for k, v in self.support.items() if v >= 20
        ]
        return {
            "court": self.court.key,
            "court_name": self.court.name,
            "courts": available_courts(),
            "case_types": case_types,
            "sides": list(SIDES),
            "counsel_choices": list(COUNSEL_CHOICES),
            "bands": [name for name, _ in BAND_RULES],
            "model": self.model_info(),
            "disclaimer": self.court.disclaimer,
        }


def available_courts() -> list[dict[str, Any]]:
    """Courts the app knows, with whether their model file is present."""
    return [{"key": c.key, "name": c.name, "available": RISK_MODEL_PATHS[c.key].exists()} for c in COURTS.values()]


_MODELS: dict[str, RiskModel] = {}
_LOCK = threading.Lock()


def get_risk_model(court: str | None = None) -> RiskModel:
    """Load a court's risk model once per process (thread-safe). Default: Delhi High Court."""
    c = court_of(court)
    with _LOCK:
        if c.key not in _MODELS:
            _MODELS[c.key] = RiskModel.from_path(RISK_MODEL_PATHS[c.key], court=c.key)
    return _MODELS[c.key]


def assess_case(court: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper: ``get_risk_model(court).assess(**kwargs)``."""
    return get_risk_model(court).assess(**kwargs)
