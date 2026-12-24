"""
Hotel booking cancellation (customer churn) prediction: reusable ML package.
Devixo Solutions · AI/ML Internship · Task 04 · Saba Ahmad

Modules
-------
data      : load the raw Kaggle CSV and clean it (missing values, duplicates, invalid rows, leakage)
outliers  : IQR outlier report and OutlierCapper (winsorising transformer)
features  : FeatureEngineer, a scikit-learn transformer that creates 22 engineered features
pipeline  : the end-to-end preprocessing + model Pipeline
models    : the five model definitions and their hyperparameter search spaces
predict   : load the saved models, score bookings, explain a single prediction
"""
from .data import load_raw, clean_data, TARGET, LEAKAGE_COLUMNS
from .outliers import detect_outliers_iqr, OutlierCapper, OUTLIER_COLUMNS
from .features import FeatureEngineer
from .pipeline import (build_preprocessor, build_pipeline, NUMERIC_FEATURES,
                       CATEGORICAL_FEATURES, HIGH_CARD_FEATURES)

__version__ = "2.0.0"
