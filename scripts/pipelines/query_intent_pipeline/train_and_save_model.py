"""Train the intent classifier on the CSV training data and save it to the
models folder.

Usage
-----
Run from the project root::

    # Full retrain from scratch (default):
    python scripts/pipelines/query_intent_pipeline/train_and_save_model.py

    # Incremental update — continue from the existing saved model:
    python scripts/pipelines/query_intent_pipeline/train_and_save_model.py --incremental

    # Incremental update with a *different* CSV of new examples only:
    python scripts/pipelines/query_intent_pipeline/train_and_save_model.py \\
        --incremental --new-data path/to/new_examples.csv

The script will:
1. Load labelled examples from ``data/query_intent/query_intent_training_data.csv``
   (and optionally a second CSV of new-only examples when ``--new-data`` is given).
2. Pre-process and train a TF-IDF + Logistic Regression pipeline.
3. Evaluate with a stratified 5-fold cross-validation and log accuracy.
4. Persist the fitted model to ``models/intent_classifier.joblib``.

Incremental mode
----------------
Because TF-IDF requires the full vocabulary to produce consistent feature
vectors, the vectoriser is always refitted on the **combined** (old + new)
corpus.  The Logistic Regression component is updated with ``warm_start=True``
so it starts from the previously saved coefficients and converges faster
rather than training from scratch.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
import joblib
import pandas as pd
from datetime import datetime, timezone

from config import QueryIntentConfig, Tags
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from databricks.connect import DatabricksSession
from pyspark.sql import SparkSession
from dotenv import load_dotenv
from pyspark.sql.functions import col, current_timestamp, to_utc_timestamp
import mlflow
from mlflow.models import infer_signature
from mlflow import MlflowClient
from delta.tables import DeltaTable

from pipelines.shared.utility import DataModel, save_to_catalog, load_data_from_databricks, log_model, register_model


# ---------------------------------------------------------------------------
# Make the project importable when run directly (python scripts/...)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]  # barrister-ai/
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

TRAINING_CSV = PROJECT_ROOT / "data" / "query_intent" / "query_intent_training_data.csv"
print(f" traing data path = {TRAINING_CSV}")
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "intent_classifier.joblib"

# ---------------------------------------------------------------------------
# Hyper-parameters (mirror those in classifier.py)
# ---------------------------------------------------------------------------

MAX_FEATURES: int = 3000
NGRAM_RANGE: tuple[int, int] = (1, 2)
C: float = 5.0
PROBABILITY_THRESHOLD: float = 0.40
FALLBACK_INTENT: str = "precedent_search"

# ---------------------------------------------------------------------------
# Label mapping  (CSV uses UPPER_CASE; classifier uses lower_snake_case)
# ---------------------------------------------------------------------------

LABEL_MAP: dict[str, str] = {
    "CASE_SUMMARIZATION": "case_summarisation",
    "CASE_SUMMARISATION": "case_summarisation",
    "CITATION_VALIDATION": "citation_validation",
    "PRECEDENT_SEARCH": "precedent_search",
}

# ---------------------------------------------------------------------------
# Text pre-processing (kept in sync with classifier.py)
# ---------------------------------------------------------------------------

_LEGAL_SYNONYMS: dict[str, str] = {
    r"\bsummarise\b": "summarize",
    r"\bvalidate\b": "verify validate",
    r"\bcheck\b": "verify check",
    r"\bconfirm\b": "verify confirm",
    r"\bprecedent\b": "precedent case law ruling",
    r"\bjudgment\b": "judgment ruling decision",
    r"\bjudgement\b": "judgment ruling decision",
}


def _preprocess(text: str) -> str:
    """Lowercase, normalise whitespace, and expand legal synonyms."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    for pattern, replacement in _LEGAL_SYNONYMS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_training_data(csv_path: Path) -> tuple[list[str], list[str]]:
    """Load and validate the training CSV.

    Expected columns: ``query``, ``intent``

    Returns
    -------
    queries, labels
        Parallel lists of pre-processed query strings and normalised intent labels.
    """
    logger.info("Loading training data from %s", csv_path)
    df = pd.read_csv(csv_path)

    required_cols = {"query", "intent"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # Drop rows with nulls in either column
    before = len(df)
    df = df.dropna(subset=["query", "intent"])
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d rows with missing values.", dropped)

    # Normalise intent labels
    df["intent"] = df["intent"].str.strip().map(LABEL_MAP)
    unknown = df["intent"].isna()
    if unknown.any():
        logger.warning(
            "Dropping %d rows with unrecognised intent labels.", unknown.sum()
        )
        df = df[~unknown]

    queries = [_preprocess(q) for q in df["query"].tolist()]
    labels = df["intent"].tolist()

    label_counts = pd.Series(labels).value_counts().to_dict()
    logger.info(
        "Loaded %d training examples. Label distribution: %s",
        len(queries),
        label_counts,
    )
    return queries, labels


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------


def build_pipeline1(warm_start: bool = False) -> Pipeline:
    """Return an unfitted TF-IDF + Logistic Regression sklearn Pipeline.

    Parameters
    ----------
    warm_start:
        When *True* the Logistic Regression is configured for warm-start so
        that previously saved coefficients can be injected before fitting,
        allowing incremental updates rather than a full retrain.
    """
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    max_features=MAX_FEATURES,
                    ngram_range=NGRAM_RANGE,
                    sublinear_tf=True,
                    analyzer="word",
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=42,
                    warm_start=warm_start,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------


def train_and_evaluate(queries: list[str], labels: list[str], warm_start: bool = False) -> Pipeline:
    """Train the pipeline with cross-validation logging, then refit on all data.

    Parameters
    ----------
    queries, labels:
        Pre-processed query strings and their intent labels.
    warm_start:
        When *True* the pipeline is built with ``warm_start=True`` on the LR
        step.  After cross-validation the LR coefficients are **not** reset, so
        the final ``fit`` continues from whatever state CV left behind.  This is
        a lightweight way to signal "continue training" rather than "start over".
    """
    pipeline = build_pipeline1(warm_start=warm_start)

    logger.info("Running 5-fold stratified cross-validation …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, queries, labels, cv=cv, scoring="accuracy")
    logger.info(
        "CV accuracy: %.4f ± %.4f  (folds: %s)",
        scores.mean(),
        scores.std(),
        [f"{s:.4f}" for s in scores],
    )

    logger.info("Fitting on the full training set …")
    pipeline.fit(queries, labels)
    logger.info("Training complete.")
    return pipeline


# ---------------------------------------------------------------------------
# Incremental update
# ---------------------------------------------------------------------------


def load_existing_model(path: Path) -> dict | None:
    """Load a previously saved model artefact, or return *None* if absent."""
    if not path.exists():
        logger.warning("No existing model found at %s — will train from scratch.", path)
        return None
    logger.info("Loading existing model from %s", path)
    return joblib.load(path)


def incremental_train(
    existing_artifact: dict,
    combined_queries: list[str],
    combined_labels: list[str],
) -> Pipeline:
    """Update an existing pipeline with new (combined old+new) training data.

    Strategy
    --------
    * **TF-IDF** — always refitted on the full combined corpus so the vocabulary
      and IDF weights reflect all data seen to date.
    * **Logistic Regression** — initialised with ``warm_start=True`` and seeded
      with the saved ``coef_`` / ``intercept_`` so the solver starts from the
      old decision boundary and converges faster instead of starting from zero.

    Parameters
    ----------
    existing_artifact:
        Dict loaded from the saved ``.joblib`` file (must contain a ``"pipeline"``
        key holding a fitted sklearn Pipeline).
    combined_queries, combined_labels:
        The *full* corpus to train on (old training data merged with new data).
    """
    old_pipeline: Pipeline = existing_artifact["pipeline"]
    old_lr = old_pipeline.named_steps["lr"]

    # Build a fresh pipeline with warm_start enabled on the LR step.
    new_pipeline = build_pipeline1(warm_start=True)
    new_lr = new_pipeline.named_steps["lr"]

    # Fit the TF-IDF first so we can transfer LR weights into the new feature space.
    logger.info("Refitting TF-IDF vectoriser on combined corpus …")
    new_tfidf = new_pipeline.named_steps["tfidf"]
    new_tfidf.fit(combined_queries)

    # Transfer previously learned LR weights if the vocabulary size matches.
    old_classes = getattr(old_lr, "classes_", None)
    if old_classes is not None:
        old_vocab_size = len(old_pipeline.named_steps["tfidf"].vocabulary_)
        new_vocab_size = len(new_tfidf.vocabulary_)
        if old_vocab_size == new_vocab_size:
            logger.info(
                "Vocabulary size unchanged (%d). Transferring LR weights from saved model.",
                new_vocab_size,
            )
            new_lr.classes_ = old_lr.classes_
            new_lr.coef_ = old_lr.coef_
            new_lr.intercept_ = old_lr.intercept_
            new_lr.n_iter_ = old_lr.n_iter_
        else:
            logger.warning(
                "Vocabulary size changed (%d → %d) — cannot transfer LR weights directly. "
                "LR will train from scratch on the combined corpus.",
                old_vocab_size,
                new_vocab_size,
            )

    logger.info("Running 5-fold stratified cross-validation on combined corpus …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(new_pipeline, combined_queries, combined_labels, cv=cv, scoring="accuracy")
    logger.info(
        "CV accuracy: %.4f ± %.4f  (folds: %s)",
        scores.mean(),
        scores.std(),
        [f"{s:.4f}" for s in scores],
    )

    logger.info("Fitting incrementally on the full combined training set …")
    new_pipeline.fit(combined_queries, combined_labels)
    logger.info("Incremental training complete.")
    return new_pipeline


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_model(pipeline: Pipeline, path: Path) -> None:
    """Persist the fitted pipeline and metadata to *path* using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "probability_threshold": PROBABILITY_THRESHOLD,
            "fallback_intent": FALLBACK_INTENT,
        },
        path,
    )
    logger.info("Model saved to %s", path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or incrementally update the intent classifier.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Full retrain from scratch:\n"
            "    python train_and_save_model.py --incremental false\n\n"
            "  Incremental update (warm-start from saved model):\n"
            "    python train_and_save_model.py --incremental true\n\n"
            "  Incremental update with extra new examples:\n"
            "    python train_and_save_model.py --incremental true --new-data data/new.csv"
        ),
    )
    parser.add_argument(
        "--incremental",
        required=True,
        type=lambda v: {"true": True, "false": False}.get(v.lower()),
        metavar="{true|false}",
        help=(
            "Required. "
            "'true'  — continue training from the existing saved model (warm-start); "
            "'false' — full retrain from scratch, ignoring any saved model."
        ),
    )
    parser.add_argument(
        "--new-data",
        metavar="CSV",
        type=Path,
        default=None,
        help=(
            "Path to a CSV file containing *only* new training examples "
            "(same format: 'query', 'intent' columns).  When supplied with "
            "--incremental true the new examples are merged with the base training "
            "CSV before fitting.  Ignored when --incremental false."
        ),
    )
    args = parser.parse_args(argv)
    if args.incremental is None:
        parser.error("--incremental must be 'true' or 'false'.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if not TRAINING_CSV.exists():
        logger.error("Training CSV not found: %s", TRAINING_CSV)
        sys.exit(1)

    # --- Load base training data ---
    queries, labels = load_training_data(TRAINING_CSV)

    # --- Incremental mode ---
    if args.incremental:
        # Optionally merge in a separate CSV of new examples.
        if args.new_data is not None:
            if not args.new_data.exists():
                logger.error("New-data CSV not found: %s", args.new_data)
                sys.exit(1)
            new_queries, new_labels = load_training_data(args.new_data)
            logger.info(
                "Merging %d new examples into the existing %d examples.",
                len(new_queries),
                len(queries),
            )
            queries = queries + new_queries
            labels = labels + new_labels

        existing = load_existing_model(MODEL_PATH)
        if existing is None:
            # No saved model — fall back to a full retrain.
            logger.info("Falling back to full retrain from scratch.")
            pipeline = train_and_evaluate(queries, labels)
        else:
            pipeline = incremental_train(existing, queries, labels)
    else:
        # --- Full retrain from scratch ---
        logger.info("Full retrain mode — ignoring any existing saved model.")
        pipeline = train_and_evaluate(queries, labels)

    save_model(pipeline, MODEL_PATH)
    logger.info("Done.  Run the app to use the saved model.")


class IntentClassifierModel:

    # scripts/pipelines/query_intent_pipeline/query_intent_config.yaml
    def __init__(self, 
                config: QueryIntentConfig = QueryIntentConfig.from_yaml(config_path="scripts/pipelines/query_intent_pipeline/query_intent_config.yaml", env="dev"),
                spark: DatabricksSession = DatabricksSession.builder.getOrCreate()) -> None:
        self.config = config
        self.spark = spark
    
    def upload_data_to_databricks(self, csv_path: Path):
        """Load and validate the training CSV.

        Expected columns: ``query``, ``intent``

        Returns
        -------
        queries, labels
            Parallel lists of pre-processed query strings and normalised intent labels.
        """
        logger.info("Loading training data from %s", csv_path)
        df = pd.read_csv(csv_path)

        required_cols = {"query", "intent"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        # Drop rows with nulls in either column
        before = len(df)
        df = df.dropna(subset=["query", "intent"])
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with missing values.", dropped)

        X_train, X_test = train_test_split(df, test_size = 0.2, random_state=42)
        save_to_catalog(
            spark= self.spark,
            train_set= X_train,
            test_set= X_test,
            schema_name= self.config.schema_name,
            catalog_name= self.config.catalog_name
        )

    def model_improved(self) -> bool:
        """Evaluate the model performance on the test set.

        Compares the current model with the latest registered model using F1-score.
        :return: True if the current model performs better, False otherwise.
        """
        client = MlflowClient()
        latest_model_version = client.get_model_version_by_alias(name=self.model_name, alias="latest-model")
        latest_model_uri = f"models:/{latest_model_version.model_id}"

        result = mlflow.models.evaluate(
            latest_model_uri,
            self.eval_data,
            targets="intent",
            model_type="classifier",
            evaluators=["default"],
        )
        metrics_old = result.metrics
        if self.metrics["f1_score"] >= metrics_old["f1_score"]:
            logger.info("Current model performs better. Returning True.")
            return True
        else:
            logger.info("Current model does not improve over latest. Returning False.")
            return False

    # ---------------------------------------------------------------------------
    # Training & evaluation
    # ---------------------------------------------------------------------------

    def build_pipeline(self, warm_start: bool = False) -> Pipeline:
        """Return an unfitted TF-IDF + Logistic Regression sklearn Pipeline.

        Parameters
        ----------
        warm_start:
            When *True* the Logistic Regression is configured for warm-start so
            that previously saved coefficients can be injected before fitting,
            allowing incremental updates rather than a full retrain.
        """
        preprocessor = ColumnTransformer(
                transformers=[
                    (
                        "tfidf",
                        TfidfVectorizer(
                            lowercase=True,
                            stop_words="english",
                            max_features=MAX_FEATURES,
                            ngram_range=NGRAM_RANGE,
                            sublinear_tf=True,
                            analyzer="word",
                        ),
                        "query",  # Passes a 1D Series of strings to TfidfVectorizer
                    )
                ],
                remainder="drop",  # Ignores extra columns like IDs or metadata
            )
        return Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "lr",
                    LogisticRegression(
                        C=C,
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=42,
                        warm_start=warm_start,
                    ),
                ),
            ]
        )

    def train_model(self, data_model: DataModel):
        print("Train Model")
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(data_model.train_set[["query"]], data_model.train_set["intent"])
        logger.info("Training complete.")
        save_model(self.pipeline, MODEL_PATH)

    # ---------------------------------------------------------------------------
    # Incremental update
    # ---------------------------------------------------------------------------


    def load_existing_model(path: Path) -> dict | None:
        """Load a previously saved model artefact, or return *None* if absent."""
        if not path.exists():
            logger.warning("No existing model found at %s — will train from scratch.", path)
            return None
        logger.info("Loading existing model from %s", path)
        return joblib.load(path)


    # ---------------------------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------------------------


if __name__ == "__main__":
    load_dotenv(".databricks.env")
    # spark =  SparkSession.builder.getOrCreate()
    spark: DatabricksSession = DatabricksSession.builder.getOrCreate()
    # spark = DatabricksSession.builder.host("https://dbc-fd3b2617-6406.cloud.databricks.com").clusterId("9f81bfa2-dbb6-4826-aeac-248db7a7bc9f").profile("Shahid").getOrCreate()
    intent_classifier_model = IntentClassifierModel(spark=spark)
    intent_classifier_model.upload_data_to_databricks("data/query_intent/query_intent_training_data_v1.csv")
    tags = {"git_sha": "abcd12345", "branch": "main"}
    data_model = load_data_from_databricks(spark= spark,
                                           catalog_name= intent_classifier_model.config.catalog_name,
                                           schema_name= intent_classifier_model.config.schema_name,
                                           query_column= "query",
                                           target_column= "intent")
    intent_classifier_model.train_model(data_model= data_model)
    run_id= log_model(experiment_name= "Intent_classifier_experiment1",
              pipeline=intent_classifier_model.pipeline,
              data_model= data_model,
              query_column= "query",
              target_column= "intent"
              )
    model_name = f"{intent_classifier_model.config.catalog_name}.{intent_classifier_model.config.schema_name}.intent_classification_model"
    register_model(model_name= model_name,
                   model_uri=f"runs:/{run_id}/LogisticRegression-pipeline-model",
                   tags= tags
                   )
