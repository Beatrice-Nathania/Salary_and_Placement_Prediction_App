"""
Session 04 – Step 2: Preprocessing
Reads ingested data, splits, scales, and saves the preprocessor artifact.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

from config.config_uts import ARTIFACTS_DIR

def preprocess(is_train = True):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Define features to use
    num = ["academic_score_avg", "total_professional_experience", 
           "is_high_achiever", "backlogs", "soft_skill_score", "technical_skill_score","cgpa"]

    # 🔹 Pipeline numerik
    numeric_pipeline = Pipeline([
        ("num_imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])

    # 🔹 Gabungkan dengan ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num)
        ]
    )
    
    if is_train:
        return preprocessor
    else:
        return num
