import pandas as pd
from pathlib import Path
import joblib
from pyspark.sql.functions import col, current_timestamp, to_utc_timestamp
from databricks.connect import DatabricksSession
from delta.tables import DeltaTable
from pydantic import BaseModel
from typing import Any
import mlflow
from mlflow.models import infer_signature
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

class DataModel(BaseModel):
    train_set_spark: Any
    train_set: Any
    test_set_spark: Any
    test_set: Any
    X_train: Any
    y_train: Any
    X_test: Any
    y_test: Any
    train_data_version: str
    test_data_version: str


PROBABILITY_THRESHOLD: float = 0.40
FALLBACK_INTENT: str = "precedent_search"

def save_to_catalog(spark: DatabricksSession, train_set: pd.DataFrame, test_set: pd.DataFrame, schema_name: str, catalog_name: str):
    """Save the train and test sets into Databricks tables.

    :param train_set: The training DataFrame to be saved.
    :param test_set: The test DataFrame to be saved.
    """
    train_set_with_timestamp = spark.createDataFrame(train_set).withColumn(
        "update_timestamp_utc", to_utc_timestamp(current_timestamp(), "UTC")
    )

    test_set_with_timestamp = spark.createDataFrame(test_set).withColumn(
        "update_timestamp_utc", to_utc_timestamp(current_timestamp(), "UTC")
    )

    train_set_with_timestamp.write.mode("overwrite").saveAsTable(
        f"{catalog_name}.{schema_name}.train_set"
    )

    test_set_with_timestamp.write.mode("overwrite").saveAsTable(
        f"{catalog_name}.{schema_name}.test_set"
    )

def load_data_from_databricks(spark: DatabricksSession, catalog_name: str, schema_name: str, query_column: str, target_column: str) -> DataModel:
    """Load training and testing data from Delta tables.

    Splits data into features (X_train, X_test) and target (y_train, y_test).
    """
    train_set_spark = spark.table(f"{catalog_name}.{schema_name}.train_set")
    train_set = train_set_spark.toPandas()
    test_set_spark = spark.table(f"{catalog_name}.{schema_name}.test_set")
    test_set = test_set_spark.toPandas()

    X_train = train_set[f"{query_column}"]
    y_train = train_set[f"{target_column}"]
    X_test = test_set[f"{query_column}"]
    y_test = test_set[f"{target_column}"]

    train_delta_table = DeltaTable.forName(spark, f"{catalog_name}.{schema_name}.train_set")
    train_data_version = str(train_delta_table.history().select("version").first()[0])
    test_delta_table = DeltaTable.forName(spark, f"{catalog_name}.{schema_name}.test_set")
    test_data_version = str(test_delta_table.history().select("version").first()[0])
    return DataModel(train_set_spark= train_set_spark,
                    train_set= train_set,
                    test_set_spark= test_set_spark,
                    test_set= test_set,
                    X_train= X_train,
                    y_train= y_train,
                    X_test= X_test,
                    y_test= y_test,
                    train_data_version= train_data_version,
                    test_data_version= test_data_version
                    )

def log_model(experiment_name: str, pipeline: Pipeline, data_model: DataModel, query_column: str, target_column: str, tags: dict[str, str], catalog_name: str, schema_name: str):
    """Log the model using MLflow."""
    print("Log Model")
    # utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(f"/Shared/{experiment_name}")
    with mlflow.start_run(tags=tags) as run:
        run_id = run.info.run_id

        signature = infer_signature(model_input=data_model.train_set, model_output=pipeline.predict(data_model.train_set))
        train_dataset = mlflow.data.from_spark(
            data_model.train_set_spark,
            table_name=f"{catalog_name}.{schema_name}.train_set",
            version=data_model.train_data_version,
        )
        mlflow.log_input(train_dataset, context="training")
        test_dataset = mlflow.data.from_spark(
            data_model.test_set_spark,
            table_name=f"{catalog_name}.{schema_name}.test_set",
            version=data_model.test_data_version,
        )
        mlflow.log_input(test_dataset, context="testing")
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="lightgbm-pipeline-model",
            signature=signature,
            input_example=data_model.test_set[0:1],
        )
        print("#" * 50)
        print(f"Model Info = {model_info}")
        print("#" * 50)
        eval_data = data_model.test_set.copy()
        preds = pipeline.predict(eval_data)
        print("Preds type:", type(preds), "len/shape:", getattr(preds, "shape", len(preds)))
        log_metrics(
            pipeline=pipeline,
            train_set= data_model.train_set,
            query_column= query_column,
            target_column= target_column
        )
        return run_id

def log_metrics(pipeline: Pipeline,train_set: Any, query_column: str, target_column: str):
    cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )
    cv_score = cross_validate(
        pipeline,
        train_set[[f"{query_column}"]],
        train_set[f"{target_column}"],
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision_macro",
            "recall": "recall_macro",
            "f1": "f1_macro"
        }
    )
    metrics = ["accuracy", "precision", "recall", "f1"]
    for metric in metrics:
        scores = cv_score[f"test_{metric}"]
        print(f"\n{metric.upper()}")
        for i, score in enumerate(scores):
            print(f"Fold {i+1}: {score:.5f}")
            mlflow.log_metric(
                f"cv_{metric}_fold_{i+1}",
                score
            )
        mean_score = scores.mean()
        std_score = scores.std()
        print(f"Mean: {mean_score:.5f}")
        print(f"Std:  {std_score:.5f}")
        mlflow.log_metric(f"cv_{metric}_mean", mean_score)
        mlflow.log_metric(f"cv_{metric}_std", std_score)

def register_model(model_name: str, model_uri: str, tags: dict[str, str] ) -> str:
    """Register model in Unity Catalog."""
    mlflow.set_registry_uri("databricks-uc")
    registered_model = mlflow.register_model(
        model_uri= model_uri,
        name=model_name,
        tags=tags,
    )
    latest_version = registered_model.version
    client = MlflowClient()
    client.set_registered_model_alias(
        name=model_name,
        alias="latest-model",
        version=latest_version,
    )
    return latest_version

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