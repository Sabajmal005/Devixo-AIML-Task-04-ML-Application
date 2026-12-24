"""
Feature engineering (Part 1). Reused from Task 03.

FeatureEngineer is a stateless scikit-learn transformer, so it can sit at the start of a Pipeline:
the same code then runs during training, cross-validation, in the saved model and in the app.
Every feature is motivated by a Task 01 finding (see the notebook for the evidence).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS)}

ENGINEERED_FEATURES = [
    "total_nights", "total_guests", "weekend_share", "has_children", "adr_per_person",
    "booking_value", "lead_time_log", "arrival_month_num", "month_sin", "month_cos",
    "arrival_weekday", "is_weekend_arrival", "is_peak_season", "is_domestic", "has_agent",
    "booked_by_company", "prev_cancel_ratio", "has_cancelled_before", "has_special_requests",
    "needs_parking", "is_long_stay", "was_on_waiting_list",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered booking features to a cleaned bookings DataFrame.

    Expects the cleaned column names produced by src.data.clean_data. Columns that a new
    booking might not have (arrival year / day, company_id) fall back to sensible defaults,
    so the transformer also works on single bookings entered in the app.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        nights = df["weekend_nights"] + df["week_nights"]
        people = df["adults"] + df["children"]

        df["total_nights"] = nights
        df["total_guests"] = people + df["babies"]
        df["weekend_share"] = np.where(nights > 0, df["weekend_nights"] / nights.replace(0, 1), 0.0)
        df["has_children"] = ((df["children"] + df["babies"]) > 0).astype(int)
        df["adr_per_person"] = df["average_daily_rate"] / people.clip(lower=1)
        df["booking_value"] = df["average_daily_rate"] * nights
        df["lead_time_log"] = np.log1p(df["lead_time"].clip(lower=0))

        month = df["arrival_date_month"].map(MONTH_NUM).fillna(1).astype(int)
        df["arrival_month_num"] = month
        df["month_sin"] = np.sin(2 * np.pi * month / 12)
        df["month_cos"] = np.cos(2 * np.pi * month / 12)
        year = df["arrival_date_year"] if "arrival_date_year" in df else pd.Series(2016, index=df.index)
        day = df["arrival_date_day_of_month"] if "arrival_date_day_of_month" in df else pd.Series(15, index=df.index)
        dates = pd.to_datetime(dict(year=year, month=month, day=day), errors="coerce")
        df["arrival_weekday"] = dates.dt.dayofweek.fillna(3).astype(int)       # 0 = Monday
        df["is_weekend_arrival"] = df["arrival_weekday"].isin([4, 5]).astype(int)  # Fri / Sat
        df["is_peak_season"] = month.isin([7, 8]).astype(int)

        df["is_domestic"] = (df["country"] == "PRT").astype(int)
        df["has_agent"] = (df["agent_id"].astype(str) != "0").astype(int)
        df["booked_by_company"] = (df["company_id"] if "company_id" in df else 0)
        df["booked_by_company"] = pd.Series(df["booked_by_company"], index=df.index).astype(int)

        history = df["previous_cancellations"] + df["previous_bookings_kept"]
        df["prev_cancel_ratio"] = np.where(history > 0,
                                           df["previous_cancellations"] / history.replace(0, 1), 0.0)
        df["has_cancelled_before"] = (df["previous_cancellations"] > 0).astype(int)
        df["has_special_requests"] = (df["special_requests"] > 0).astype(int)
        df["needs_parking"] = (df["parking_spaces"] > 0).astype(int)
        df["is_long_stay"] = (nights >= 7).astype(int)
        df["was_on_waiting_list"] = (df["waiting_list_days"] > 0).astype(int)
        return df

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(base + [f for f in ENGINEERED_FEATURES if f not in base], dtype=object)
