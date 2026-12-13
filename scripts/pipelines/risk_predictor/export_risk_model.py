"""Export the Legal Risk Predictor notebook model into a portable bundle for Barrister-AI.

The notebook (``legal_risk_predictor_poc.ipynb``) saved ``legal_risk_model.joblib`` with its own ``Prep``
class pickled under ``__main__`` and pandas 3 objects inside, so the repo cannot load it directly. This
script, run once in the notebook's environment, writes:

* ``models/legal_risk_model.joblib``   – fitted sklearn objects + plain Python values only
* ``models/legal_risk_model_card.json`` – training scope, library versions, test metrics, case types

It also recomputes the training-set count per case type (used by the confidence check, not saved by the
notebook) by repeating the notebook's exact load / label / time-split steps (cells 3, 5 and 12).

Usage (notebook environment, e.g. Anaconda)::

    /opt/anaconda3/bin/python scripts/pipelines/risk_predictor/export_risk_model.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from barrister_ai.risk_prediction.features import case_type_of  # noqa: E402

NOTEBOOK_DIR = Path.home() / "open_india_law" / "legal_risk_predictor"
SEED = 42
CLASSES = ["WIN", "LOSE", "NO_CLEAR"]
EXPECTED_TRAIN_ROWS = 192_117  # printed by notebook cell 12
SELECTED_ROW = "Selected (Model 3) + base-rate recalibration"


class Prep:  # stand-in so pickle can restore the notebook's __main__.Prep instance
    pass


def train_case_type_counts(parquet: Path, outcome_map: dict[str, str]) -> pd.Series:
    """Case-type counts over the notebook's training split (cells 3, 5, 12)."""
    raw = pd.read_parquet(
        parquet, columns=["case_id", "chunk_index", "title", "disposition", "decision_date", "year"]
    )
    cases = (raw.sort_values(["case_id", "chunk_index"]).drop_duplicates("case_id")
                .set_index("case_id").drop(columns="chunk_index"))
    del raw
    cases["outcome"] = cases.disposition.map(outcome_map)
    labelled = cases[cases.outcome.notna()]
    dd = pd.to_datetime(labelled.decision_date, errors="coerce", format="mixed")
    dd = dd.fillna(pd.to_datetime(labelled.year.astype(str) + "-07-01"))
    rng = np.random.default_rng(SEED)
    split = np.select([dd < "2024-01-01", dd < "2024-04-01"], ["pre", "recal"], "test").astype(object)
    pre_idx = np.flatnonzero(split == "pre")
    split[pre_idx] = np.where(rng.random(len(pre_idx)) < 0.10, "val", "train")
    train = labelled[split == "train"]
    if len(train) != EXPECTED_TRAIN_ROWS:
        raise SystemExit(f"train split has {len(train):,} rows, notebook had {EXPECTED_TRAIN_ROWS:,}")
    return train.title.map(case_type_of).value_counts()


def test_metrics(metrics_csv: Path) -> dict[str, float]:
    m = pd.read_csv(metrics_csv)
    row = m[m.model == SELECTED_ROW].iloc[0]
    aucs = [row.AUC_WIN, row.AUC_LOSE, row.AUC_NO_CLEAR]
    return {
        "split": row.split, "accuracy": round(row.accuracy, 4), "macro_f1": round(row.macro_F1, 4),
        "log_loss": round(row.log_loss, 4), "auc_win": round(row.AUC_WIN, 4),
        "auc_lose": round(row.AUC_LOSE, 4), "auc_no_clear": round(row.AUC_NO_CLEAR, 4),
        "mean_auc": round(float(np.mean(aucs)), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-model", type=Path, default=NOTEBOOK_DIR / "legal_risk_model.joblib")
    ap.add_argument("--metrics", type=Path, default=NOTEBOOK_DIR / "model_metrics.csv")
    ap.add_argument("--parquet", type=Path, default=NOTEBOOK_DIR.parent / "in_delhi_judgments.parquet")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models")
    args = ap.parse_args(argv)

    sys.modules["__main__"].Prep = Prep
    src = joblib.load(args.source_model)
    prep = src["prep"]

    counts = train_case_type_counts(args.parquet, src["outcome_map"])
    top80 = set(map(str, prep.top["case_type"]))
    if set(counts.index[:80]) != top80:
        raise SystemExit("recomputed case-type counts do not reproduce the notebook's top-80 case types")
    print(f"self-check OK: {int(counts.sum()):,} training cases, top-80 case types match")

    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    bundle = {
        "tfidf": prep.tfidf, "ohe": prep.ohe, "scaler": prep.scaler,
        "lr_model": src["lr_model"], "text_lr": src["text_lr"], "gb_model": src["gb_model"],
        "top": {k: [str(v) for v in idx] for k, idx in prep.top.items()},
        "year_fill": float(prep.year_fill),
        "cat_levels": {k: [str(v) for v in levels] for k, levels in prep.cat_levels.items()},
        "bias": [float(b) for b in src["bias"]],
        "best": str(src["best"]),
        "classes": list(src["classes"]),
        "case_type_support": {str(k): int(v) for k, v in counts.items()},
        "versions": versions,
        "trained_on": src["trained_on"],
    }
    if bundle["classes"] != CLASSES:
        raise SystemExit(f"unexpected class order {bundle['classes']}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "legal_risk_model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    card = {
        "name": "Barrister-AI Litigation Risk Predictor (PoC)",
        "court": "Delhi High Court",
        "trained_on": src["trained_on"],
        "versions": versions,
        "test_metrics": test_metrics(args.metrics),
        "bands": list(src["band_rules"]),
        "case_types": [{"case_type": k, "n": int(v)} for k, v in counts.items() if v >= 20],
    }
    card_path = args.out_dir / "legal_risk_model_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"wrote {model_path} ({model_path.stat().st_size / 1e6:.1f} MB) and {card_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
