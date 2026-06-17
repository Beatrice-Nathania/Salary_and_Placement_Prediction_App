"""
Session 04 – Step 3: Training
Trains a Random Forest classifier and logs to MLflow.
"""

import pandas as pd
import mlflow
import mlflow.sklearn
from src.utils.io import save_artifact
from config.config_uts import (
    LG_C, LG_MAXITER, LG_PENALTY, RFR_MD, RFR_MSS, RFR_N_ESTIMATOR,
    MLFLOW_TRACKING_URI, ARTIFACT_PIPELINE, ARTIFACT_PIPELINE_RF, MLFLOW_TRACKING_URI2
)

def train_car(pipeline, train_prepro):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("Streamlit--Pipeline--logreg")

    X_train = train_prepro.drop(columns = ["placement_status"], axis = 1)
    y_train = train_prepro["placement_status"]

    with mlflow.start_run() as run:
        mlflow.log_param("max_iter", LG_MAXITER)
        mlflow.log_param("C", LG_C)

        pipeline.fit(X_train, y_train)
        mlflow.sklearn.log_model(pipeline, name="model_logreg", registered_model_name="uts_model")
        save_artifact(pipeline, ARTIFACT_PIPELINE)
        print(f"Pipeline trained. Run ID: {run.info.run_id}")
        return run.info.run_id

def train_num(pipeline, train_prepro):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("Streamlit--Pipeline--RFR")

    X_train = train_prepro.drop(columns = ["salary_package_lpa"], axis = 1)
    y_train = train_prepro["salary_package_lpa"]

    with mlflow.start_run() as run:
        mlflow.log_param("max_depth", RFR_MD)
        mlflow.log_param("min_sample_split", RFR_MSS)
        mlflow.log_param("n_estimator", RFR_N_ESTIMATOR)

        pipeline.fit(X_train, y_train)
        mlflow.sklearn.log_model(pipeline, name="model_RF", registered_model_name="uts_model2")
        save_artifact(pipeline, ARTIFACT_PIPELINE_RF)
        print(f"Pipeline trained. Run ID: {run.info.run_id}")
        return run.info.run_id

