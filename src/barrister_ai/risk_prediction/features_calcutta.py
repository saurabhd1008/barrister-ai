"""Feature engineering for the Calcutta High Court (West Bengal) risk model.

The Delhi feature code (``features.py``, verbatim from the notebook) assumes Delhi's judgment header:
``... Petitioner Through: <counsel> versus ... Respondent Through: <counsel>`` followed by ``CORAM``.
Calcutta orders are written differently::

    Sl No.21 Ct. No.15 WPA 12849 of 2025 Tanmoy Das -vs- The State of West Bengal & Ors.
    Mr. A. Roy ...for the petitioner  Ms. B. Dey ...for the State  No one appears for ...

so the header cleaning, counsel and judge parsers are rewritten here. The output columns are the same as
the Delhi ``build_features`` (same CAT / NUM inputs), so the same model recipe and ``RiskModel`` apply.

Leakage rules specific to this court:

* Calcutta headers often run into the order itself ("None appears on behalf of the parties ...
  Accordingly, dismissed for default"). The header text is cut at the first sentence of order narrative.
* Registry stamps such as ``[ALLOWED]``, ``[REJECTED]``, ``Partly Allowed``, ``ARDR`` and ``DNP``
  (dismissed for non-prosecution) are removed with the rest of the decision vocabulary.
* "No one appears for the petitioner" is read as counsel status ``none`` (the equivalent of Delhi's
  ``Through: None``) but never reaches the text features.
"""

from __future__ import annotations

import datetime as _dt
import re

import pandas as pd

from barrister_ai.risk_prediction.features import DATE_PHRASES, MONTHS, ORDINALS, case_type_of

# Dispositions recorded by the Calcutta High Court, mapped to the notebook's three outcomes. The Delhi map
# (notebook cell 5) is extended with the "<verb> AS / FOR <reason>" variants this court uses.
OUTCOME_MAP = {
    # petitioner wins
    "ALLOWED": "WIN", "PARTLY ALLOWED": "WIN", "QUASHED": "WIN", "ACQUITTED": "WIN", "STAYED": "WIN",
    "SUCCEED": "WIN",
    # petitioner loses
    "DISMISSED": "LOSE", "REJECTED": "LOSE", "CONVICTED": "LOSE", "DISMISSED FOR DEFAULT": "LOSE",
    "DISMISSED FOR NON PROSECUTION": "LOSE", "DISMISSED AS NON PROSECUTION": "LOSE",
    "DISMISSED FOR WANT OF PROSECUTION": "LOSE", "DISMISSED AS NOT MAINTAINABLE": "LOSE",
    "DISPOSED AS NOT MAINTAINABLE": "LOSE", "REJECTED AS NOT MAINTAINABLE": "LOSE",
    "DISMISSED AS REJECTED": "LOSE", "DISMISSED ON CONTEST": "LOSE", "RULE DISCHARGED": "LOSE",
    # no clear winner
    "DISPOSED": "NO_CLEAR", "WITHDRAWN": "NO_CLEAR", "REMANDED": "NO_CLEAR", "ADJOURNED SINE DIE": "NO_CLEAR",
    "DISMISSED AS WITHDRAWN": "NO_CLEAR", "DISPOSED AS WITHDRAWN": "NO_CLEAR",
    "WITHDRAWN AS INFRUCTUOUS": "NO_CLEAR", "DISMISSED AS NOT PRESSED": "NO_CLEAR",
    "DISMISSED AS INFRUCTUOUS": "NO_CLEAR", "DISMISSED AS INFRACTUOUS": "NO_CLEAR",
    "DISPOSED AS INFRUCTUOUS": "NO_CLEAR", "DISPOSED AS ABATED": "NO_CLEAR", "DISMISSED AS ABATED": "NO_CLEAR",
}
# not a judgement on the case: TRANSFERRED*, DEREGISTERED, DROPPED, CONVERTED, STRUCK OFF, PARTLY DISPOSED


def outcome_of(disposition: object) -> str | None:
    """WIN / LOSE / NO_CLEAR for a recorded disposition, or None when it is not a judgement."""
    if not isinstance(disposition, str):
        return None
    return OUTCOME_MAP.get(" ".join(disposition.upper().split()))


# Start of the order narrative. Everything from here on was written at or after the hearing.
NARRATIVE = re.compile(
    r"\b(?:NONE|NO ONE|NOBODY)\s+(?:APPEAR|IS PRESENT|PRESENT)|\bNOT REPRESENTED\b|\bTHE COURT\s*:|"
    r"\b(?:THE|THIS) MATTER\b|\bTHIS (?:WRIT|APPLICATION|APPEAL|REVISION|PETITION|REVISIONAL|CONTEMPT|CASE|IS)\b|"
    r"\bIN THIS\b|\bHEARD\b|\bLEARNED\b|\bLD\.\s|\bHEARING\b|\bJUDG(?:E)?MENT ON\b|\bDATE\s*:|\bDATED\s*:|"
    r"\bON THE PRAYER\b|\bACCORDINGLY\b|\bNO ACCOMMODATION\b|\bSUBMIT|\bPURSUANT\b|\bBY CONSENT\b|"
    r"\bAFFIDAVIT\b|\bLET\b|\bLIST\b|\bRE-?LIST|\bPLACED\b|\bCALLED ON\b|\bAT THE TIME OF\b|\bOLD MATTER|"
    r"\bWARNING LIST\b|\bTODAY\b|\b(?:THE )?PREVIOUS\b|\b(?:DOES|DO|DID) NOT WANT\b|\bWRITTEN INSTRUCTION|\bTAKEN ON RECORD\b|\bSPEAKS?\b|\bWHEN\b|\b(?:FIRST|SECOND|THIRD) CALL\b|"
    r"\bUNREPRESENTED\b|\bREMAINS?\b|\bTHE PRESENT\b|\bDESPITE\b|\bIN SPITE\b|\bGRIEVANCE\b|\bNONE\b|"
    r"\bBOTH (?:THE )?PARTIES\b|\bSAME\b|\bEARLIER\b|\bPENDING\b|\bIT IS\b|\bIT APPEARS\b|\bWE\b|"
    r"\bPRAY(?:S|ED|ING|ER)?\b|\bPREFERRED\b|\bCHALLENG|\bASSAIL|\bIMPUGN|\bSEEK|\bSOUGHT\b|"
    r"\bREPORT\b|\bSUPPLEMENTARY\b|\bOPPOS|\bARGU|\bCONTEND|\bAPPEAR(?:S|ED|ING)\b|\bPERUS|\bCONSIDER|"
    r"\bON RECORD\b|\bALREADY\b|\bINSTRUCTION|\bSUBMISSION|\bOCCASION|\bADJOURN|\bDISPOSAL\b|"
    r"\bIN VIEW OF\b|\bTHE (?:ISSUE|FACTS?|ORDER|QUESTION|CASE|POINT|PROSECUTION|DEFACTO)\b|\bPROPOSED\b|"
    r"\bHEADING\b|\bMENTION|\bBY AN ORDER\b|\bVIDE\b|\bORDER DATED\b|\bINTERIM\b|"
    r"\bTHE (?:PETITIONER|APPELLANT|APPLICANT|REVIEW|WRIT|CONTEMPT|PRAYER|INSTANT|PRESENT)"
    r"S?\s+(?:IS|ARE|HAS|HAVE|STATES?|SEEKS?|PRAYS?|APPLICANT|APPLICATION|PETITION|PETITIONER)\b|"
    r"(?<![A-Z0-9\./])\d{1,2}\s*\.\s+(?=[A-Z])(?!\d)"
)
STAMP = re.compile(r"\[[^\]]{0,25}\]")                      # registry stamps: [ALLOWED], [REJECTED], [DD]
OUTCOME_WORDS = re.compile(
    r"\b(?:ALLOW|DISMISS|DISPOS|QUASH|REJECT|WITHDR[AE]W|ACQUIT|CONVICT|REMAND|GRANT|SET\s+ASIDE|SUSTAIN|"
    r"UPHELD|UPHOLD|DECREED|ABATED|ACCORDINGLY|PARTLY|DISCHARG|ABSOLUTE|INFRUCTUOUS|INFRACTUOUS|DEFAULT|"
    r"PRESSED|ARDR|DNP|SUCCEED|TRANSFERRED|STAY|STAYED|DIRECTED|DIRECTION)[A-Z]*\b"
)
SPACE = re.compile(r"\s+")


def clean_header(desc: object) -> str:
    """Case-number, parties and counsel part of a Calcutta header; no order text, dates, numbers or stamps."""
    u = desc.upper() if isinstance(desc, str) else ""
    u = STAMP.sub(" ", u)
    u = DATE_PHRASES.sub(" ", u)
    m = NARRATIVE.search(u)
    if m:
        u = u[: m.start()]
    u = MONTHS.sub(" ", u)
    u = OUTCOME_WORDS.sub(" ", u)
    u = re.sub(r"\d+", " ", u)
    u = ORDINALS.sub(" ", u)
    return SPACE.sub(" ", re.sub(r"[^A-Z&\.\(\) ]+", " ", u)).strip()


PET_WORD = r"(?:WRIT\s+)?(?:PETITIONER|APPELLANT|APPLICANT|PLAINTIFF|REVISIONIST|DECREE[- ]HOLDER|CLAIMANT)S?"
RES_WORD = (r"(?:STATE|RESPONDENT|OPPOSITE|O\.\s?P|DEFENDANT|UNION|U\.\s?O\.\s?I|CORPORATION|KMC|BANK|"
            r"BOARD|COMMISSION|AUTHORITY|DEPARTMENT|INCOME|CUSTOMS|WBSEDCL|RAILWAY|C\.?B\.?I|E\.?D|POLICE|"
            r"INSURANCE|COMPANY|CONTEMNOR|ALLEGED|PRIVATE|DEBTOR|JUDGMENT[- ]DEBTOR)")
NONE_FOR = r"(?:NONE|NO ONE|NOBODY)\s+(?:APPEARS?|APPEARED|IS PRESENT|PRESENT)\s+(?:FOR|ON BEHALF OF)\s+(?:THE\s+)?"
_COUNSEL_P = re.compile(rf"(?:…|\.\.|-\s|:)\s*FOR\s+(?:THE\s+)?{PET_WORD}|FOR\s+THE\s+{PET_WORD}\s*:|"
                        rf"ON BEHALF OF THE {PET_WORD}\s*[.:]?\s*$|ADV(?:OCATE)?S?\.?\s*(?:…|\.\.|,)?\s*FOR THE {PET_WORD}")
_COUNSEL_R = re.compile(rf"(?:…|\.\.|-\s|:)\s*FOR\s+(?:THE\s+)?(?:{RES_WORD})|FOR\s+THE\s+{RES_WORD}[A-Z\s]*:")
_NONE_P = re.compile(rf"{NONE_FOR}(?:{PET_WORD}|PARTIES|EITHER|ANY OF THE PARTIES)|"
                     rf"\b{PET_WORD}\s+(?:IS\s+|ARE\s+)?NOT REPRESENTED|"
                     r"(?:NONE|NO ONE|NOBODY)\s+APPEARS?\s+(?:ON REPEATED CALL|WHEN|IN SPITE|DESPITE|AT THE TIME)")
_NONE_R = re.compile(rf"{NONE_FOR}(?:{RES_WORD}|PARTIES|EITHER|ANY OF THE PARTIES)")
_IN_PERSON_P = re.compile(rf"\b{PET_WORD}\s*(?:APPEARS?\s+|IS\s+PRESENT\s+)?IN[- ]PERSON|IN[- ]PERSON\b\W*(?:FOR THE )?{PET_WORD}")
_IN_PERSON_R = re.compile(rf"\b(?:RESPONDENT|OPPOSITE PARTY|DEFENDANT)S?(?:\s+NO\.?\s*\d+)?\s*(?:APPEARS?\s+)?IN[- ]PERSON")


def counsel_status(desc: object, side: str) -> str:
    """'counsel' / 'none' / 'in_person' / 'unknown' for petitioner ('p') or respondent ('r')."""
    u = SPACE.sub(" ", desc.upper()) if isinstance(desc, str) else ""
    if side == "p":
        if _NONE_P.search(u):
            return "none"
        if _IN_PERSON_P.search(u):
            return "in_person"
        if _COUNSEL_P.search(u) or re.search(r"APPEARANCE\s*:", u):
            return "counsel"
        return "unknown"
    if _NONE_R.search(u):
        return "none"
    if _IN_PERSON_R.search(u):
        return "in_person"
    if _COUNSEL_R.search(u):
        return "counsel"
    return "unknown"


PARTY_RULES = [  # first match wins; the Delhi rules with West Bengal bodies added
    ("STATE",       r"\bSTATE\b|\bPOLICE\b|\bC\.?B\.?I\b|DIRECTORATE OF ENFORCEMENT|\bN\.?C\.?B\b|\bW\.?\s?B\.?\b(?=.*\bSTATE\b)"),
    ("UNION",       r"UNION OF INDIA|\bU\.?\s?O\.?\s?I\b|\bMINISTRY\b|GOVT\.? OF INDIA|GOVERNMENT OF INDIA"),
    ("TAX",         r"INCOME TAX|\bCIT\b|COMMISSIONER OF (?:INCOME|CUSTOMS|CENTRAL|SERVICE|GST|STATE TAX|REVENUE)|"
                    r"\bDCIT\b|\bACIT\b|\bITO\b|PR\.? COMMISSIONER|SALES TAX|\bGST\b|COMMERCIAL TAX"),
    ("PUBLIC_BODY", r"MUNICIPAL|\bKMC\b|\bKMDA\b|\bWBSEDCL\b|\bWBSETCL\b|\bWBHIDCO\b|\bHIDCO\b|\bCESC\b(?!.*LTD)|"
                    r"AUTHORITY|\bBOARD\b|UNIVERSITY|COMMISSION|CORPORATION OF|\bGOVT\b|GOVERNMENT|"
                    r"DIRECTOR(?:ATE)? OF|\bREGISTRAR\b|PANCHAYAT|ZILLA PARISHAD|DISTRICT MAGISTRATE|"
                    r"\bCOLLECTOR\b|\bRAILWAY|PORT TRUST|SYAMA PRASAD MOOKERJEE PORT|\bCOMMISSIONER\b|\bSECRETARY\b"),
    ("INSURER",     r"INSURANCE|ASSURANCE"),
    ("BANK",        r"\bBANK\b"),
    ("COMPANY",     r"\bPVT\b|PRIVATE|\bLTD\b|LIMITED|\bLLP\b|\bCORP|\bCOMPANY\b|INDUSTRIES|\bINC\b|\bM/S\b"),
]


def party_kind(name: object) -> str:
    s = name.upper() if isinstance(name, str) else ""
    if not s.strip() or "PICTURE" in s:
        return "UNKNOWN"
    for kind, pat in PARTY_RULES:
        if re.search(pat, s):
            return kind
    return "INDIVIDUAL"


_JUDGE_STOP = {
    "AND", "DATE", "DATED", "DATE:", "ON", "THE", "IN", "OF", "WITH", "VS", "VS.", "VERSUS", "J", "J.",
    "ORDER", "JUDGMENT", "JUDGEMENT", "SITTING", "HON'BLE", "HON’BLE", "HONBLE", "MR.", "MRS.", "MS.",
    "FOR", "PRESENT", "BEFORE", "COURT", "APPELLATE", "ORIGINAL", "SIDE", "CIRCUIT", "BENCH", "CORAM",
}
_JUDGE_START = re.compile(r"\bJUSTICE\s+")
_CASE_TOKEN = re.compile(r"^(?:[A-Z]\.){3,}$|^(?:WPA|WPO|CRR|CRM|CRA|FMA|FMAT|MAT|SAT|CPAN|APO|APOT|AP|CS|EC|IA|CAN|GA|"
                         r"RVW|CO|SA|FA|PLA|ITAT|WP|W\.P\.|C\.R\.M\.|C\.R\.R\.|M\.A\.T\.|F\.M\.A\.)[\.:\(]?")


def judge_of(desc: object) -> str:
    """First judge named after 'JUSTICE' in the header (up to three name tokens), else 'UNKNOWN'."""
    u = SPACE.sub(" ", desc.upper()) if isinstance(desc, str) else ""
    m = _JUDGE_START.search(u)
    if not m:
        return "UNKNOWN"
    name = []
    for tok in u[m.end():].split(" ")[:4]:
        tok = tok.strip(",;")
        if (not tok or tok in _JUDGE_STOP or any(ch.isdigit() for ch in tok) or ":" in tok
                or _CASE_TOKEN.match(tok) or not re.match(r"^[A-Z][A-Z\.\(\)'’]*$", tok)):
            break
        name.append(tok)
        if len(name) == 3:
            break
    while name and len(name[-1].strip(".")) <= 1:              # drop a trailing lone initial
        name.pop()
    return " ".join(name) if name else "UNKNOWN"


MULTI = re.compile(r"\b(?:ORS|ANR|OTHERS|ANOTHER)\b")
MATTER_NO = re.compile(r"\d+\s*(?:/|\bOF\b)\s*(?:19|20)\d{2}\b")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same columns as the Delhi ``build_features``. df needs: title, description, petitioner, respondent,
    date_of_registration (dd-mm-yyyy)."""
    desc = df["description"].fillna("")
    up = desc.str.upper()
    X = pd.DataFrame(index=df.index)
    X["header"] = desc.map(clean_header)
    X["case_type"] = df["title"].map(case_type_of)
    X["pet_kind"] = df["petitioner"].map(party_kind)
    X["res_kind"] = df["respondent"].map(party_kind)
    X["pet_counsel"] = desc.map(lambda d: counsel_status(d, "p"))
    X["res_counsel"] = desc.map(lambda d: counsel_status(d, "r"))
    X["judge"] = desc.map(judge_of)
    X["pet_multi"] = df["petitioner"].fillna("").str.upper().str.contains(MULTI).astype(int)
    X["res_multi"] = df["respondent"].fillna("").str.upper().str.contains(MULTI).astype(int)
    X["n_matters"] = up.str.count(MATTER_NO).clip(upper=10)
    X["filing_year"] = pd.to_datetime(df["date_of_registration"], format="%d-%m-%Y", errors="coerce").dt.year
    X["header_missing"] = (desc.str.strip() == "").astype(int)
    return X


_COUNSEL_LINE = {
    "p": {"advocate": "Mr. A. Advocate …for the petitioner.", "none": "",
          "in_person": "Petitioner in person."},
    "r": {"advocate": "Mr. B. Advocate …for the respondent.", "none": "",
          "in_person": "Respondent in person."},
}


def compose_header(
    case_type: str,
    petitioner: str,
    respondent: str,
    petitioner_counsel: str = "advocate",
    respondent_counsel: str = "advocate",
    filing_year: int | None = None,
) -> str:
    """A Calcutta-style order header built from form fields (case no., parties, appearance lines)."""
    from barrister_ai.risk_prediction.features import COUNSEL_CHOICES

    for choice in (petitioner_counsel, respondent_counsel):
        if choice not in COUNSEL_CHOICES:
            raise ValueError(f"counsel must be one of {COUNSEL_CHOICES}, got {choice!r}")
    year = filing_year or _dt.date.today().year
    parts = ["IN THE HIGH COURT AT CALCUTTA", f"{(case_type or '').strip()} 1 of {year}".strip()]
    parts.append(f"{(petitioner or '').strip()} -Vs- {(respondent or '').strip()}".strip())
    parts += [_COUNSEL_LINE["p"][petitioner_counsel], _COUNSEL_LINE["r"][respondent_counsel]]
    none = [s for s, c in (("petitioner", petitioner_counsel), ("respondent", respondent_counsel)) if c == "none"]
    if len(none) == 2:
        parts.append("None appears on behalf of the parties.")
    elif none:
        parts.append(f"None appears on behalf of the {none[0]}.")
    return " ".join(p for p in parts if p)
