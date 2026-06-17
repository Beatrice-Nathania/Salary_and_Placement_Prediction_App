from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from config.config_uts import LG_C, LG_MAXITER, RFR_MD,RFR_MSS,RFR_N_ESTIMATOR, RANDOM_STATE
from src.features.pre_processing import preprocess


def model_pipeline_ps() -> Pipeline:
    preprocessor_x = preprocess(True)
    lg = LogisticRegression(C= LG_C, max_iter= LG_MAXITER)
    pipeline = Pipeline([
        ("preprocessing_x", preprocessor_x),
        ("classifier", lg),
    ])
    return pipeline

def model_pipeline_spl() -> Pipeline:
    preprocessor_x = preprocess(True)
    rfr = RandomForestRegressor(max_depth=RFR_MD, min_samples_split=RFR_MSS, n_estimators=RFR_N_ESTIMATOR, random_state= RANDOM_STATE)
    pipeline = Pipeline([
        ("preprocessing_x", preprocessor_x),
        ("classifier", rfr),
    ])
    return pipeline
