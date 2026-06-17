from mlflow.tracking import MlflowClient
import mlflow
from config.config_uts import MLFLOW_TRACKING_URI

def promote_model_to_production(model_name):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    # ambil versi terbaru
    versions = client.search_model_versions(f"name='{model_name}'")
    latest_version = max(int(v.version) for v in versions)

    # pindahkan ke Production
    client.set_registered_model_alias(
        name=model_name,
        version=str(latest_version),
        alias="Production"
    )

    # List all registered models
    if model_name == "uts_model2":
        print("=== Registered Models ===") 
        for rm in client.search_registered_models():
            print(f"\nModel: {rm.name}")
            print(f"Latest versions:")
            for mv in rm.latest_versions:
                full_mv = client.get_model_version(rm.name, mv.version)
                print(f"  - Version {full_mv.version}")
                print(f"    Aliases: {full_mv.aliases}")
                print(f"    Run ID: {full_mv.run_id}")

    # versions = client.search_model_versions(f"name='{model_name}'")
    print(f"Model {model_name} version {latest_version} → PRODUCTION")
    
    # for v in versions:
    #     print(f"Deleting version {v.version}")
    #     client.delete_model_version(
    #         name=model_name,
    #         version=v.version
    #     )

    # print("All versions deleted.")