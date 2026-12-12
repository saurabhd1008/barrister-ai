
import pandas as pd

from dotenv import load_dotenv
from pathlib import Path
import logging
from databricks.connect import DatabricksSession
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from pipelines.shared.utility import DataModel, save_to_catalog, load_data_from_databricks, log_model, register_model, save_model

logger = logging.getLogger(__name__)

MAX_FEATURES: int = 3000
NGRAM_RANGE: tuple[int, int] = (1, 2)
C: float = 5.0

PROJECT_ROOT = Path(__file__).resolve().parents[3] 
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "domain_relelvanc.joblib"

class DomainRelevanceModel:

    def __init__(self, 
                spark: DatabricksSession = DatabricksSession.builder.getOrCreate()) -> None:
        self.spark = spark
    
    def upload_data_to_databricks(self, csv_path: Path, schema_name: str, catalog_name: str):
        """Load and validate the training CSV.

        Expected columns: ``query``, ``intent``

        Returns
        -------
        queries, labels
            Parallel lists of pre-processed query strings and normalised intent labels.
        """
        logger.info("Loading training data from %s", csv_path)
        df = pd.read_csv(csv_path)

        required_cols = {"query", "label"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {missing}")

        # Drop rows with nulls in either column
        before = len(df)
        df = df.dropna(subset=["query", "label"])
        dropped = before - len(df)
        if dropped:
            logger.warning("Dropped %d rows with missing values.", dropped)

        X_train, X_test = train_test_split(df, test_size = 0.2, random_state=42)
        save_to_catalog(
            spark= self.spark,
            train_set= X_train,
            test_set= X_test,
            schema_name= schema_name,
            catalog_name= catalog_name
        )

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
        self.pipeline.fit(data_model.train_set[["query"]], data_model.train_set["label"])
        logger.info("Training complete.")
        save_model(self.pipeline, MODEL_PATH)


if __name__ == "__main__":
    load_dotenv(".databricks.env")
    spark: DatabricksSession = DatabricksSession.builder.getOrCreate()
    intent_classifier_model = DomainRelevanceModel(spark=spark)
    catalog_name = "domain_relevance_dev"
    schema_name = "domain_relevance"
    query_column = "query"
    target_column = "label"
    # intent_classifier_model.upload_data_to_databricks("data/domain_relevance/domain_relevance_dataset_v1.csv",
    #                                                   schema_name= schema_name,
    #                                                   catalog_name= catalog_name)
    tags = {"git_sha": "abcd12345", "branch": "main"}

    data_model = load_data_from_databricks(spark= spark,
                                           catalog_name= catalog_name,
                                           schema_name= schema_name,
                                           query_column= query_column,
                                           target_column= target_column)
    intent_classifier_model.train_model(data_model= data_model)
    run_id= log_model(experiment_name= "domain_relevance_experiment1",
              pipeline=intent_classifier_model.pipeline,
              data_model= data_model,
              query_column= query_column,
              target_column= target_column,
              tags= tags,
              catalog_name= catalog_name,
              schema_name= schema_name
              )
    model_name = f"{catalog_name}.{schema_name}.domain_relevance_model"
    register_model(model_name= model_name,
                   model_uri=f"runs:/{run_id}/LogisticRegression-pipeline-model",
                   tags= tags
                   )