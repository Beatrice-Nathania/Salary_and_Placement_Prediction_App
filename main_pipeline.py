from config.config_uts import ACCURACY_THRESHOLD
from src.data.data_ingestion import ingest_data, split_data_ps, split_data_spl
from src.pipelines.sklearn_pipeline import model_pipeline_ps, model_pipeline_spl
from src.models.modeltrain import train_car, train_num
from src.models.evaluation import evaluate_ps
from src.models.evaluation_lpa import evaluate_lpa
from src.feature_engineering.feat_eng import feature_engine
from src.registry.model_registry import promote_model_to_production
from config.config_uts import DATA_ING_DIR
import pandas as pd

def main():
    print("=" * 50)
    print("Approach B – sklearn Pipeline")
    print("=" * 50)

    print("\nStep 1: Data Ingestion")
    ingest_data()

    print("\nStep 2: Load and Feature Engineering")
    df = pd.read_csv(DATA_ING_DIR / "B.csv")
    df = feature_engine(df, True)

    print("\nStep 3: Split the data")
    train_scaled, test_scaled = split_data_ps(df)
    train_scaled2, test_scaled2 = split_data_spl(df)

    print("\nStep 4: Build and Train Pipeline")
    pipeline_train_ps = model_pipeline_ps()
    pipeline_train_spl = model_pipeline_spl()

    run_id = train_car(pipeline_train_ps, train_scaled)
    run_id2 = train_num(pipeline_train_spl, train_scaled2)

    print("\nStep 5: Evaluation")
    accuracy, precision, recall = evaluate_ps(test_scaled, run_id)
    r2, mae, rmse = evaluate_lpa(test_scaled2, run_id2)

    print("\nStep 6: Model Registry Alias")
    promote_model_to_production("uts_model")
    promote_model_to_production("uts_model2")

    print("\n" + "=" * 50)
    if accuracy >= ACCURACY_THRESHOLD and rmse < 2:
        print(f"Model LOGREG APPROVED (accuracy={accuracy:.3f})")
        print(f"Model RFR APPROVED (rmse={rmse:.3f})")
    else:
        print(f"Model LOGREG REJECTED (accuracy={accuracy:.3f} < {ACCURACY_THRESHOLD})")
        print(f"Model RFR REJECTED (rmse={rmse:.3f} < {2})")


if __name__ == "__main__":
    main()
