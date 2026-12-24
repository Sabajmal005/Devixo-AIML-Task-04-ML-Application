"""
Reusable preprocessing + model pipeline.

    raw cleaned bookings
        -> OutlierCapper     (new in Task 04: clip heavy tails to training-set 99th percentile)
        -> FeatureEngineer   (22 engineered features, from Task 03)
        -> ColumnTransformer (only the selected features are kept)
             numerical   : median imputer -> StandardScaler
             categorical : most-frequent imputer -> OneHotEncoder
             high-card   : TargetEncoder (country, agent_id; cross-fitted, no leakage)
        -> model

Everything is fitted on the training data only (also inside every CV fold), and the saved model
accepts raw booking rows, which is what the Streamlit app sends it.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from .features import FeatureEngineer
from .outliers import OutlierCapper

# Features selected in Task 03 (redundancy + mutual-information filter, validated with CV): 37 features.
NUMERIC_FEATURES = [
    "lead_time", "arrival_date_week_number", "weekend_nights", "adults", "children",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_kept", "booking_changes",
    "average_daily_rate", "parking_spaces", "special_requests", "total_nights", "total_guests",
    "weekend_share", "has_children", "adr_per_person", "booking_value", "lead_time_log",
    "month_sin", "month_cos", "is_peak_season", "is_domestic", "has_agent", "booked_by_company",
    "prev_cancel_ratio", "has_cancelled_before", "has_special_requests",
]
CATEGORICAL_FEATURES = ["hotel_type", "meal_plan", "market_segment", "distribution_channel",
                        "reserved_room_type", "deposit_type", "customer_type"]
HIGH_CARD_FEATURES = ["country", "agent_id"]


def build_preprocessor(numeric=None, categorical=None, high_card=None, random_state=42):
    """ColumnTransformer that scales numbers, one-hot encodes and target-encodes categories."""
    numeric = NUMERIC_FEATURES if numeric is None else list(numeric)
    categorical = CATEGORICAL_FEATURES if categorical is None else list(categorical)
    high_card = HIGH_CARD_FEATURES if high_card is None else list(high_card)
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         categorical),
        ("te", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("target", TargetEncoder(target_type="binary", random_state=random_state))]),
         high_card),
    ], remainder="drop", verbose_feature_names_out=True)


def build_pipeline(model, cap_outliers=True, random_state=42):
    """Full end-to-end pipeline: outlier capping -> feature engineering -> preprocessing -> model."""
    steps = [("outliers", OutlierCapper() if cap_outliers else "passthrough"),
             ("features", FeatureEngineer()),
             ("prep", build_preprocessor(random_state=random_state)),
             ("model", model)]
    return Pipeline(steps)
