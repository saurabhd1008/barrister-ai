"""Train the Legal Risk Predictor on Calcutta High Court (West Bengal) judgments.

Same recipe as ``legal_risk_predictor_poc.ipynb`` (Delhi), applied to ``in_calcutta_judgments.parquet``:

1. one row per case; disposition -> WIN / LOSE / NO_CLEAR (``features_calcutta.OUTCOME_MAP``)
2. features from ``features_calcutta.build_features`` (Calcutta header format, same columns as Delhi)
3. time split: train <= 2023 (90%) / validation (random 10%) / recalibration Jan-Mar 2024 / test Apr 2024-2025
4. Model 1 logistic regression (C picked on validation), Model 2 stacked gradient boosting, Model 3 average;
   the model with the best mean AUC on the recalibration slice is kept, then base-rate recalibrated
5. writes the portable bundle the app loads (``models/legal_risk_model_calcutta.joblib`` + card), the
   metrics table, test-set predictions (for demo cases) and summary statistics for slides.

Usage (notebook environment)::

    /opt/anaconda3/bin/python scripts/pipelines/risk_predictor/train_calcutta_model.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report, confusion_matrix,
                             f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from barrister_ai.risk_prediction.features import CAT, NUM  # noqa: E402
from barrister_ai.risk_prediction.features_calcutta import OUTCOME_MAP, build_features, outcome_of  # noqa: E402
from barrister_ai.risk_prediction.model import BAND_RULES, band  # noqa: E402

SEED = 42
CLASSES = ["WIN", "LOSE", "NO_CLEAR"]
DATA = Path.home() / "open_india_law" / "in_calcutta_judgments.parquet"
REPORT_DIR = Path.home() / "open_india_law" / "legal_risk_predictor" / "calcutta"
TRAINED_ON = ("Calcutta HC decisions <= 2023 (90%); validated on random 10%; recalibrated Jan-Mar 2024; "
              "tested Apr 2024-2025")
# "EXEMPTION" is not checked: here it comes from party names such as "CIT (EXEMPTION)", not order text.
LEAK = re.compile(r"ALLOW|DISMISS|DISPOS|QUASH|REJECT|ACQUIT|CONVICT|REMAND|GRANT|SUBJECT TO|"
                  r"ACCORDINGLY|DEFAULT|INFRUCTUOUS|PARTLY|DISCHARG|ABSOLUTE|\bDNP\b|ARDR|NOT WANT")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Prep:
    """Notebook cell 14: vocabularies fitted on training rows only."""

    def fit(self, X):
        self.top = {"case_type": X.case_type.value_counts().index[:80], "judge": X.judge.value_counts().index[:150]}
        self.year_fill = float(X.filing_year.median())
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=20, max_features=60000, sublinear_tf=True,
                                     token_pattern=r"(?u)\b[A-Z][A-Z\.\(\)&]+\b", lowercase=False)
        self.tfidf.fit(X.header)
        C = self._cats(X)
        self.ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(C)
        self.scaler = StandardScaler().fit(self._nums(X))
        self.cat_levels = {c: sorted(C[c].unique()) for c in CAT}
        return self

    def _cats(self, X):
        C = X[CAT].copy()
        for c, keep in self.top.items():
            C[c] = C[c].where(C[c].isin(keep), "OTHER")
        return C

    def _nums(self, X):
        N = X[NUM].astype(float).copy()
        N["filing_year"] = N["filing_year"].fillna(self.year_fill)
        return N

    def text(self, X):
        return self.tfidf.transform(X.header)

    def linear(self, X):
        return sparse.hstack([self.text(X), self.ohe.transform(self._cats(X)),
                              sparse.csr_matrix(self.scaler.transform(self._nums(X)))]).tocsr()

    def tree(self, X):
        C = self._cats(X)
        T = pd.DataFrame({c: pd.Categorical(C[c], categories=self.cat_levels[c]).codes for c in CAT}, index=X.index)
        return pd.concat([T, self._nums(X)], axis=1)


def ordered(model, P):
    return P[:, [list(model.classes_).index(c) for c in CLASSES]]


def metrics(name, yt, P):
    pred = np.array(CLASSES)[P.argmax(1)]
    Y = np.stack([(yt == c) for c in CLASSES], 1).astype(int)
    return {"model": name, "log_loss": log_loss(Y, P), "accuracy": accuracy_score(yt, pred),
            "macro_F1": f1_score(yt, pred, average="macro"),
            "AUC_WIN": roc_auc_score(Y[:, 0], P[:, 0]), "AUC_LOSE": roc_auc_score(Y[:, 1], P[:, 1]),
            "AUC_NO_CLEAR": roc_auc_score(Y[:, 2], P[:, 2]), "Brier_WIN": brier_score_loss(Y[:, 0], P[:, 0])}


def adjust(P, b):
    Q = P * np.exp(b)
    return Q / Q.sum(1, keepdims=True)


def _fit_lr(X, y, C, max_iter):
    return LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs").fit(X, y)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet", type=Path, default=DATA)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args(argv)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. load, one row per case
    cols = ["case_id", "chunk_index", "title", "description", "petitioner", "respondent", "disposition",
            "date_of_registration", "decision_date", "year", "case_number"]
    raw = pd.read_parquet(args.parquet, columns=cols)
    cases = (raw.sort_values(["case_id", "chunk_index"]).drop_duplicates("case_id")
                .set_index("case_id").drop(columns="chunk_index"))
    del raw
    cases["outcome"] = cases.disposition.map(outcome_of)
    labelled = cases[cases.outcome.notna()].copy()
    log(f"{len(cases):,} cases, {len(labelled):,} labelled")

    # 2. features
    feats = build_features(labelled)
    log("features built")

    # 3. split (notebook cell 12)
    dd = pd.to_datetime(labelled.decision_date, errors="coerce", format="mixed")
    dd = dd.fillna(pd.to_datetime(labelled.year.astype(str) + "-07-01"))
    rng = np.random.default_rng(SEED)
    split = np.select([dd < "2024-01-01", dd < "2024-04-01"], ["pre", "recal"], "test").astype(object)
    pre_idx = np.flatnonzero(split == "pre")
    split[pre_idx] = np.where(rng.random(len(pre_idx)) < 0.10, "val", "train")
    y = labelled.outcome.values
    split_mix = {}
    for s in ["train", "val", "recal", "test"]:
        m = split == s
        split_mix[s] = {"n": int(m.sum()), **pd.Series(y[m]).value_counts(normalize=True)[CLASSES].round(3).to_dict()}
        log(f"{s:5s} {split_mix[s]}")
    tr, va, rc, te = (split == "train"), (split == "val"), (split == "recal"), (split == "test")

    prep = Prep().fit(feats[tr])
    vocab = prep.tfidf.get_feature_names_out()
    leaks = [w for w in vocab if LEAK.search(w)]
    if leaks:
        raise SystemExit(f"outcome / order words leaked into features: {leaks[:20]}")
    log(f"leakage guard passed: {len(vocab):,} text features")
    Xl = {k: prep.linear(feats[m]) for k, m in [("tr", tr), ("va", va), ("rc", rc), ("te", te)]}
    yd = {"tr": y[tr], "va": y[va], "rc": y[rc], "te": y[te]}

    results = {}
    prior = pd.Series(yd["tr"]).value_counts(normalize=True)[CLASSES].values
    ct_prior = pd.crosstab(feats.case_type[tr], yd["tr"])[CLASSES]
    ct_prior = (ct_prior + 20 * prior).div(ct_prior.sum(1) + 20, axis=0)

    def ct_probs(m):
        return np.vstack(feats.case_type[m].map(lambda c: ct_prior.loc[c].values if c in ct_prior.index else prior).values)

    for s, m in [("va", va), ("te", te)]:
        results[("Baseline A: overall prior", s)] = metrics("Baseline A: overall prior", yd[s], np.tile(prior, (m.sum(), 1)))
        results[("Baseline B: case-type prior", s)] = metrics("Baseline B: case-type prior", yd[s], ct_probs(m))

    # 4a. Model 1: logistic regression, C chosen on validation log loss (grid fitted in parallel)
    grid = [0.03, 0.1, 0.3, 1.0]
    lrs = Parallel(n_jobs=min(args.jobs, len(grid)))(delayed(_fit_lr)(Xl["tr"], yd["tr"], C, 400) for C in grid)
    lls = [log_loss(yd["va"], m.predict_proba(Xl["va"]), labels=m.classes_) for m in lrs]
    best_i = int(np.argmin(lls))
    lr_model, best_c = lrs[best_i], grid[best_i]
    log("LR val log loss " + ", ".join(f"C={c}: {v:.4f}" for c, v in zip(grid, lls)) + f" -> C={best_c}")
    P_lr = {s: ordered(lr_model, lr_model.predict_proba(Xl[s])) for s in ["va", "rc", "te"]}
    for s in ["va", "te"]:
        results[("Model 1: logistic regression", s)] = metrics("Model 1: logistic regression", yd[s], P_lr[s])

    # 4b. Model 2: gradient boosting on structured features + out-of-fold text probabilities
    Xt_tr = prep.text(feats[tr])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xt_tr, yd["tr"]))
    fold_models = Parallel(n_jobs=args.jobs)(delayed(_fit_lr)(Xt_tr[a], yd["tr"][a], 1.0, 300) for a, _ in folds)
    oof = np.zeros((tr.sum(), 3))
    for m, (_, b) in zip(fold_models, folds):
        oof[b] = ordered(m, m.predict_proba(Xt_tr[b]))
    text_lr = _fit_lr(Xt_tr, yd["tr"], 1.0, 300)

    def tree_input(X):
        T = prep.tree(X)
        P = ordered(text_lr, text_lr.predict_proba(prep.text(X)))
        for i, c in enumerate(CLASSES):
            T[f"text_p_{c}"] = P[:, i]
        return T

    Xg_tr = prep.tree(feats[tr]).assign(**{f"text_p_{c}": oof[:, i] for i, c in enumerate(CLASSES)})
    Xg = {"va": tree_input(feats[va]), "rc": tree_input(feats[rc]), "te": tree_input(feats[te])}
    cat_mask = [c in CAT for c in Xg_tr.columns]
    gb_model = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=80,
                                              l2_regularization=1.0, categorical_features=cat_mask,
                                              early_stopping=True, validation_fraction=0.1, random_state=SEED)
    gb_model.fit(Xg_tr, yd["tr"])
    log(f"GB trained, {gb_model.n_iter_} rounds")
    P_gb = {s: ordered(gb_model, gb_model.predict_proba(Xg[s])) for s in ["va", "rc", "te"]}
    for s in ["va", "te"]:
        results[("Model 2: gradient boosting (stacked)", s)] = metrics("Model 2: gradient boosting (stacked)", yd[s], P_gb[s])

    # 5. selection on Jan-Mar 2024, then base-rate recalibration
    P_avg = {s: (P_lr[s] + P_gb[s]) / 2 for s in ["va", "rc", "te"]}
    for s in ["va", "te"]:
        results[("Model 3: average of 1 and 2", s)] = metrics("Model 3: average of 1 and 2", yd[s], P_avg[s])
    CAND = {"lr": P_lr, "gb": P_gb, "avg": P_avg}
    NAMES = {"lr": "Model 1: logistic regression", "gb": "Model 2: gradient boosting (stacked)",
             "avg": "Model 3: average of 1 and 2"}
    sel = pd.DataFrame({**{NAMES[k]: metrics(NAMES[k], yd["rc"], P["rc"]) for k, P in CAND.items()},
                        "Baseline B: case-type prior": metrics("", yd["rc"], ct_probs(rc))}).T[
        ["AUC_WIN", "AUC_LOSE", "AUC_NO_CLEAR"]].astype(float)
    sel["mean_AUC"] = sel.mean(1)
    log("selection slice:\n" + sel.round(3).to_string())
    BEST = max(CAND, key=lambda k: sel.loc[NAMES[k], "mean_AUC"])
    P_best = dict(CAND[BEST])
    Yrc = np.stack([(yd["rc"] == c) for c in CLASSES], 1).astype(int)
    BIAS = np.r_[0, minimize(lambda b: log_loss(Yrc, adjust(P_best["rc"], np.r_[0, b])), x0=np.zeros(2)).x]
    log(f"selected {NAMES[BEST]}, offsets {BIAS.round(3)}")
    P_best["te"] = adjust(P_best["te"], BIAS)
    sel_name = f"Selected ({NAMES[BEST].split(':')[0]}) + base-rate recalibration"
    results[(sel_name, "te")] = metrics(sel_name, yd["te"], P_best["te"])

    # contested cases: both sides represented or unknown (drops "no one appears" default dismissals)
    Xte = feats[te]
    contested = ((Xte.pet_counsel != "none") & (Xte.res_counsel != "none")).values
    results[(sel_name, "te_contested")] = metrics(sel_name, yd["te"][contested], P_best["te"][contested])
    ct_te = ct_probs(te)
    results[("Baseline B: case-type prior", "te_contested")] = metrics(
        "Baseline B: case-type prior", yd["te"][contested], ct_te[contested])

    res = pd.DataFrame([dict(v, split=k[1]) for k, v in results.items()])
    res["split"] = res.split.map({"va": "validation (random 10%, ≤2023)", "te": "test (Apr 2024–2025)",
                                  "te_contested": "test, contested only (Apr 2024–2025)"})
    res.to_csv(args.report_dir / "model_metrics_calcutta.csv", index=False)
    log("test metrics:\n" + res[res.split.str.startswith("test")].set_index(["split", "model"]).round(3).to_string())

    # 6. report statistics
    pred = np.array(CLASSES)[P_best["te"].argmax(1)]
    report = classification_report(yd["te"], pred, labels=CLASSES, digits=3, output_dict=True)
    cm = confusion_matrix(yd["te"], pred, labels=CLASSES, normalize="true")
    score = 100 * P_best["te"][:, 0]
    dec = pd.qcut(score, 10, labels=False, duplicates="drop") + 1
    deciles = pd.DataFrame({"decile": dec, "score": score, "won": yd["te"] == "WIN", "lost": yd["te"] == "LOSE"}
                           ).groupby("decile").mean()
    bands = pd.Series([band(p[0], p[1], p[2]) for p in P_best["te"]])
    bt = pd.crosstab(bands, yd["te"], normalize="index")[CLASSES].join(bands.value_counts().rename("n"))
    bt = bt.loc[[b for b, _ in BAND_RULES if b in bt.index]]
    names = np.r_[prep.tfidf.get_feature_names_out(), prep.ohe.get_feature_names_out(), NUM]
    ci = list(lr_model.classes_)
    coef = pd.Series(lr_model.coef_[ci.index("WIN")] - lr_model.coef_[ci.index("LOSE")], index=names)
    tm = res[res.split == "test (Apr 2024–2025)"].set_index("model")
    tc = res[res.split == "test, contested only (Apr 2024–2025)"].set_index("model")
    counts = feats.case_type[tr].value_counts()

    def card_metrics(row, split_name):
        aucs = [row.AUC_WIN, row.AUC_LOSE, row.AUC_NO_CLEAR]
        return {"split": split_name, "accuracy": round(row.accuracy, 4), "macro_f1": round(row.macro_F1, 4),
                "log_loss": round(row.log_loss, 4), "auc_win": round(row.AUC_WIN, 4),
                "auc_lose": round(row.AUC_LOSE, 4), "auc_no_clear": round(row.AUC_NO_CLEAR, 4),
                "mean_auc": round(float(np.mean(aucs)), 4)}

    stats = {
        "n_cases": int(len(cases)), "n_labelled": int(len(labelled)), "split_mix": split_mix,
        "outcome_mix_all": labelled.outcome.value_counts(normalize=True)[CLASSES].round(3).to_dict(),
        "lr_C": best_c, "gb_rounds": int(gb_model.n_iter_), "selected": NAMES[BEST], "bias": BIAS.round(3).tolist(),
        "selection_slice": sel.round(3).to_dict(orient="index"),
        "n_text_features": int(len(vocab)),
        "classification_report": report, "confusion_matrix": cm.round(3).tolist(),
        "deciles": deciles.round(3).reset_index().to_dict(orient="records"),
        "bands": bt.round(3).reset_index(names="band").to_dict(orient="records"),
        "contested_share_test": round(float(contested.mean()), 3),
        "top_win_inputs": coef.nlargest(20).round(3).to_dict(), "top_lose_inputs": coef.nsmallest(20).round(3).to_dict(),
        "counsel_mix": {c: pd.crosstab(feats[c], labelled.outcome, normalize="index")[CLASSES].round(3)
                        .join(feats[c].value_counts().rename("n")).to_dict(orient="index") for c in ["pet_counsel", "res_counsel"]},
        "judge_parsed": round(float((feats.judge != "UNKNOWN").mean()), 3),
        "filing_year_missing": round(float(feats.filing_year.isna().mean()), 3),
    }
    (args.report_dir / "calcutta_stats.json").write_text(json.dumps(stats, indent=2, default=float), encoding="utf-8")

    # test-set predictions, for demo-case selection
    out = labelled.loc[te, ["title", "description", "petitioner", "respondent", "disposition", "outcome",
                            "date_of_registration", "decision_date", "case_number"]].copy()
    out[["p_win", "p_lose", "p_no_clear"]] = P_best["te"]
    out = out.join(Xte[CAT + NUM])
    out.to_parquet(args.report_dir / "calcutta_test_predictions.parquet")

    # 7. portable bundle for the app (same keys as export_risk_model.py) + model card
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    bundle = {
        "court": "calcutta",
        "tfidf": prep.tfidf, "ohe": prep.ohe, "scaler": prep.scaler,
        "lr_model": lr_model, "text_lr": text_lr, "gb_model": gb_model,
        "top": {k: [str(v) for v in idx] for k, idx in prep.top.items()},
        "year_fill": float(prep.year_fill),
        "cat_levels": {k: [str(v) for v in levels] for k, levels in prep.cat_levels.items()},
        "bias": [float(b) for b in BIAS], "best": str(BEST), "classes": CLASSES,
        "case_type_support": {str(k): int(v) for k, v in counts.items()},
        "versions": versions, "trained_on": TRAINED_ON, "outcome_map": OUTCOME_MAP,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "legal_risk_model_calcutta.joblib"
    joblib.dump(bundle, model_path, compress=3)
    card = {
        "name": "Barrister-AI Litigation Risk Predictor (PoC) - Calcutta High Court",
        "court": "Calcutta High Court (West Bengal)",
        "trained_on": TRAINED_ON,
        "versions": versions,
        "test_metrics": card_metrics(tm.loc[sel_name], "test (Apr 2024–2025)"),
        "test_metrics_contested": card_metrics(tc.loc[sel_name], "test, contested only (Apr 2024–2025)"),
        "bands": [b for b, _ in BAND_RULES],
        "case_types": [{"case_type": k, "n": int(v)} for k, v in counts.items() if v >= 20],
    }
    (args.out_dir / "legal_risk_model_calcutta_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    log(f"wrote {model_path} ({model_path.stat().st_size / 1e6:.1f} MB); total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
