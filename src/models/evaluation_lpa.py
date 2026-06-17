"""
Session 04 – Step 4: Evaluation
Loads model from MLflow run, evaluates on test set, and logs metrics.
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from config.config_uts import MLFLOW_TRACKING_URI

def evaluate_lpa(valid_prepro, run_id):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    x_test = valid_prepro.drop(columns = ["salary_package_lpa"], axis = 1)
    y_test = valid_prepro["salary_package_lpa"]

    model = mlflow.sklearn.load_model(f"runs:/{run_id}/model_RF")

    preds = model.predict(x_test)
    # Hitung Metrik
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds)) # Root Mean Squared Error

    mlflow.set_experiment("Evaluation-RFR")
    with mlflow.start_run():
        mlflow.log_metric("r2",  r2)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)

    print(f"\n{"Random Forest Regression ":<20} | r2 = {r2:.3f}  | mae = {mae:.3f}  | rmse = {rmse:.3f}")
    return r2, mae, rmse


if __name__ == "__main__":
    evaluate_lpa(None, None)
