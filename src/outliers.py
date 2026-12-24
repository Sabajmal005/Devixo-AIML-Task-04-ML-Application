"""
Outlier detection and treatment (Part 1, new in Task 04).

detect_outliers_iqr() reports how many values fall outside the Tukey fences (Q1 - k*IQR, Q3 + k*IQR).
OutlierCapper is a scikit-learn transformer that clips numerical columns to percentiles learned on the
training data only (winsorising). It sits inside the Pipeline, so the same limits are applied in
cross-validation, in the saved model and to bookings typed into the Streamlit app.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Heavy-tailed numerical inputs (checked in the notebook). Engineered features are derived from these.
OUTLIER_COLUMNS = ["lead_time", "weekend_nights", "week_nights", "adults", "children", "babies",
                   "previous_cancellations", "previous_bookings_kept", "booking_changes",
                   "waiting_list_days", "average_daily_rate", "parking_spaces", "special_requests"]


def detect_outliers_iqr(df, columns=OUTLIER_COLUMNS, k=1.5):
    """Return a table with the IQR fences and the number / share of outliers per column."""
    rows = []
    for col in columns:
        x = df[col].astype(float)
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((x < lo) | (x > hi)).sum())
        rows.append({"column": col, "Q1": q1, "Q3": q3, "IQR": iqr, "lower_fence": lo,
                     "upper_fence": hi, "min": x.min(), "max": x.max(), "outliers": n,
                     "outliers_%": round(100 * n / len(x), 2)})
    return pd.DataFrame(rows).set_index("column").sort_values("outliers", ascending=False)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """Clip the given numerical columns to [lower_q, upper_q] percentiles of the training data."""

    def __init__(self, columns=None, lower_q=0.0, upper_q=0.99):
        self.columns = columns
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        cols = [c for c in (self.columns or OUTLIER_COLUMNS) if c in df]
        self.limits_ = {c: (float(df[c].quantile(self.lower_q)), float(df[c].quantile(self.upper_q)))
                        for c in cols}
        return self

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for c, (lo, hi) in self.limits_.items():
            if c in df:
                df[c] = np.clip(df[c].astype(float), lo, hi)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
