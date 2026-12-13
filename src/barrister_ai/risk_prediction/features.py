"""Feature engineering for the Legal Risk Predictor.

Everything between the ``BEGIN NOTEBOOK CELL 9`` / ``END NOTEBOOK CELL 9`` markers is copied verbatim
from ``legal_risk_predictor_poc.ipynb`` (section 4, "Feature engineering"). Do not edit it here without
retraining: the model's reported metrics depend on these features being computed identically.
"""

from __future__ import annotations

import datetime as _dt
import re

import pandas as pd

# ----- BEGIN NOTEBOOK CELL 9 (verbatim) -----
CUT = re.compile(r"\bCORAM\b|O\s?R\s?D\s?E\s?R\b|J\s?U\s?D\s?G\s?M\s?E\s?N\s?T\b|\bORDER\b|\bJUDGMENT\b|%")
DATE_PHRASES = re.compile(r"(?:JUDGMENT|ORDER)\s+(?:DELIVERED|PRONOUNCED|RESERVED)\s+ON|DATE OF (?:DECISION|ORDER|JUDGMENT)|"
                          r"DECIDED ON|RESERVED ON|PRONOUNCED ON|PAGE\s*\d*\s*OF\s*\d*", re.I)
VERSUS = re.compile(r"\bVERSUS\b|\bVS\.?\b|\bV/S\b")
PARTY_MARK = re.compile(r"PETITIONER|APPELLANT|APPLICANT|PLAINTIFF|REVISIONIST")
# decision vocabulary must never reach the model, wherever it appears in the header
OUTCOME_WORDS = re.compile(r"\b(?:ALLOW|DISMISS|DISPOS|QUASH|REJECT|WITHDR[AE]W|ACQUIT|CONVICT|REMAND|GRANT|SET\s+ASIDE|"
                           r"SUSTAIN|UPHELD|UPHOLD|ALLOWED|DECREED|ABATED|EXEMPTION|SUBJECT\s+TO|ACCORDINGLY)[A-Z]*\b")
ORDINALS = re.compile(r"\b(?:ST|ND|RD|TH)\b")
RESP_MARK = re.compile(r"RESPONDENT|DEFENDANT")
# order text that sometimes follows the counsel block without a CORAM/ORDER marker
ORDER_START = re.compile(r"\+|EXEMPTION|SUBJECT TO|ACCORDINGLY|\bLIST\b|\bRENOTIFY\b|\bISSUE NOTICE\b")
MONTHS = re.compile(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*\b", re.I)
JUDGE = re.compile(r"JUSTICE\s+([A-Z][A-Z\.\s]{3,40}?)(?=\s+(?:HON|O R D E R|ORDER|JUDGMENT|J\.|%|\d|\(|$))")

def clean_header(desc):
    """Keep the parties/counsel part of the header; drop decision-date phrases, the bench/order text, and numbers."""
    u = desc.upper() if isinstance(desc, str) else ""
    u = DATE_PHRASES.sub(" ", u)
    anchor = VERSUS.search(u) or PARTY_MARK.search(u)          # only cut after the party block
    start = anchor.end() if anchor else 0
    r = RESP_MARK.search(u, start)
    if r:                                                      # keep ~150 chars of respondent counsel, no more
        u = u[: r.end() + 150]
    cuts = [m.start() for m in (CUT.search(u, start), ORDER_START.search(u, r.end() if r else start)) if m]
    u = u[: min(cuts)] if cuts else u
    u = MONTHS.sub(" ", u)
    u = OUTCOME_WORDS.sub(" ", u)
    u = re.sub(r"\d+", " ", u)
    u = ORDINALS.sub(" ", u)
    return re.sub(r"[^A-Z&\.\(\) ]+", " ", u).strip()

def counsel_status(desc, side):
    """'counsel' / 'none' (Through: None) / 'in_person' / 'unknown' for petitioner ('p') or respondent ('r')."""
    u = desc.upper() if isinstance(desc, str) else ""
    pat = r"PETITIONER|APPELLANT|APPLICANT|PLAINTIFF|REVISIONIST" if side == "p" else r"RESPONDENT|DEFENDANT"
    m = re.search(pat, u)
    if not m:
        return "unknown"
    seg = u[m.end(): m.end() + 120]
    if re.search(r"THROUGH\s*:?\s*(NONE|NEMO)", seg):
        return "none"
    if "IN PERSON" in seg:
        return "in_person"
    if re.search(r"THROUGH|REPRESENTED BY|ADV|COUNSEL|\bAPP\b|\bSC\b", seg):
        return "counsel"
    return "unknown"

PARTY_RULES = [  # first match wins
    ("STATE",       r"\bSTATE\b|\bNCT\b|\bPOLICE\b|\bC\.?B\.?I\b|DIRECTORATE OF ENFORCEMENT|\bN\.?C\.?B\b"),
    ("UNION",       r"UNION OF INDIA|\bMINISTRY\b|GOVT\.? OF INDIA|GOVERNMENT OF INDIA"),
    ("TAX",         r"INCOME TAX|\bCIT\b|COMMISSIONER OF (?:INCOME|CUSTOMS|CENTRAL|SERVICE|GST)|\bDCIT\b|\bACIT\b|\bITO\b|PR\.? COMMISSIONER"),
    ("PUBLIC_BODY", r"\bDDA\b|DELHI DEVELOPMENT|MUNICIPAL|\bMCD\b|\bNDMC\b|AUTHORITY|\bBOARD\b|UNIVERSITY|COMMISSION|CORPORATION OF DELHI|\bGOVT\b|GOVERNMENT|DIRECTOR(?:ATE)? OF|\bDTC\b|\bDSIIDC\b|\bREGISTRAR\b"),
    ("INSURER",     r"INSURANCE|ASSURANCE"),
    ("BANK",        r"\bBANK\b"),
    ("COMPANY",     r"\bPVT\b|PRIVATE|\bLTD\b|LIMITED|\bLLP\b|\bCORP|\bCOMPANY\b|INDUSTRIES|\bINC\b"),
]
def party_kind(name):
    s = name.upper() if isinstance(name, str) else ""
    if not s.strip() or "PICTURE" in s:          # blank or OCR debris
        return "UNKNOWN"
    for kind, pat in PARTY_RULES:
        if re.search(pat, s):
            return kind
    return "INDIVIDUAL"

def case_type_of(title):
    m = re.match(r"\s*([^/\s]+)", title.upper() if isinstance(title, str) else "")
    return m.group(1) if m else "UNKNOWN"

def build_features(df):
    """df needs: title, description, petitioner, respondent, date_of_registration (dd-mm-yyyy)."""
    desc = df["description"].fillna("")
    X = pd.DataFrame(index=df.index)
    X["header"] = desc.map(clean_header)
    X["case_type"] = df["title"].map(case_type_of)
    X["pet_kind"] = df["petitioner"].map(party_kind)
    X["res_kind"] = df["respondent"].map(party_kind)
    X["pet_counsel"] = desc.map(lambda d: counsel_status(d, "p"))
    X["res_counsel"] = desc.map(lambda d: counsel_status(d, "r"))
    X["judge"] = desc.str.upper().str.extract(JUDGE, expand=False).str.replace(r"\s+", " ", regex=True).str.strip().fillna("UNKNOWN")
    X["pet_multi"] = df["petitioner"].fillna("").str.upper().str.contains(r"\b(?:ORS|ANR|OTHERS)\b").astype(int)
    X["res_multi"] = df["respondent"].fillna("").str.upper().str.contains(r"\b(?:ORS|ANR|OTHERS)\b").astype(int)
    X["n_matters"] = desc.str.count(r"\d+\s*/\s*\d{4}").clip(upper=10)   # connected matters listed in the header
    X["filing_year"] = pd.to_datetime(df["date_of_registration"], format="%d-%m-%Y", errors="coerce").dt.year
    X["header_missing"] = (desc.str.strip() == "").astype(int)
    return X
# ----- END NOTEBOOK CELL 9 -----

# Input columns, as in notebook cell 14.
CAT = ["case_type", "pet_kind", "res_kind", "pet_counsel", "res_counsel", "judge"]
NUM = ["pet_multi", "res_multi", "n_matters", "filing_year", "header_missing"]

COUNSEL_CHOICES = ("advocate", "none", "in_person")
_COUNSEL_TEXT = {"advocate": "Advocate", "none": "None", "in_person": "In Person"}


def compose_header(
    case_type: str,
    petitioner: str,
    respondent: str,
    petitioner_counsel: str = "advocate",
    respondent_counsel: str = "advocate",
    filing_year: int | None = None,
) -> str:
    """Build a judgment-style header from form fields, in the format of the notebook's worked examples.

    The model reads counsel status and party text from this header, so users who do not have the real
    header still get those features set. A single ``1/<year>`` case number keeps ``n_matters`` at 1,
    as in a real header.
    """
    for choice in (petitioner_counsel, respondent_counsel):
        if choice not in COUNSEL_CHOICES:
            raise ValueError(f"counsel must be one of {COUNSEL_CHOICES}, got {choice!r}")
    year = filing_year or _dt.date.today().year
    parts = ["IN THE HIGH COURT OF DELHI AT NEW DELHI +", f"{(case_type or '').strip()} 1/{year}".strip()]
    if (petitioner or "").strip():
        parts.append(petitioner.strip())
    # counsel_status() reads a 120-character window after "PETITIONER"; in a short composed header that
    # window would reach the respondent's "Through: ..." and misread it. Whitespace pads the gap without
    # changing any text feature (TF-IDF tokens, case number count, party/judge parsing).
    parts.append(f"..... Petitioner Through: {_COUNSEL_TEXT[petitioner_counsel]}" + " " * 120 + "versus")
    if (respondent or "").strip():
        parts.append(respondent.strip())
    parts.append(f"..... Respondent Through: {_COUNSEL_TEXT[respondent_counsel]}")
    return " ".join(parts)
