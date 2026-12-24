"""About page: dataset, method, limitations and author."""
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # app/ folder, for "common"

from common import footer, get_meta, setup_page

setup_page("About", "ℹ️")
meta = get_meta()
ds = meta["dataset"]
best = meta["models"][meta["best_model"]]

st.title("ℹ️ About this Application")
st.markdown(f"""
### Purpose
Hotels lose revenue when guests cancel: in this data **{ds['cancel_rate']:.1%}** of bookings were cancelled, about
**€11.5 million** of booked room revenue (Task 01). This application predicts the risk of cancellation when a booking is made,
so staff can act early: ask for a deposit, send a reminder, or plan controlled overbooking. In churn terms, a cancellation is a
customer who leaves before the service is delivered.

### Data
**Hotel Booking Demand** (Antonio, Almeida & Nunes, *Data in Brief* 22, 2019; Kaggle `jessemostipak/hotel-booking-demand`):
{ds['raw_rows']:,} real bookings of a City Hotel (Lisbon) and a Resort Hotel (Algarve), arrivals July 2015 to August 2017,
{ds['raw_columns']} columns. After cleaning: **{ds['clean_rows']:,} bookings** ({ds['train_rows']:,} train / {ds['test_rows']:,} test).

### Pipeline (one scikit-learn Pipeline, saved with Joblib and Pickle)
1. **Cleaning:** missing values (company → flag, agent → 0, country → Unknown, children → 0), duplicates removed,
   invalid rows removed, leakage columns dropped.
2. **Outliers:** detected with IQR and z-score; capped at the training 99th percentile (`OutlierCapper`).
3. **Feature engineering:** 22 features (stay length, price per person, booking value, log lead time, cyclical month,
   domestic guest, agent/company flags, cancellation history, commitment flags); 37 selected.
4. **Encoding and scaling:** StandardScaler, OneHotEncoder, TargetEncoder (country, agent).
5. **Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (HistGB), XGBoost, tuned with
   GridSearchCV / RandomizedSearchCV (3-fold CV, F1). Best by CV F1: **{best['name']}**, threshold {best['threshold']}
   chosen on out-of-fold predictions.

### How to read a prediction
* **Probability** is the model's score from 0 to 100%. Models trained with class weights give slightly inflated
  probabilities, so treat it as a ranking of risk rather than an exact chance.
* **Prediction** compares the probability with the model's decision threshold.
* **Risk band:** Low < 40% ≤ Medium < 70% ≤ High.
* **Why this prediction?** replaces each input by the values of 100 real bookings and shows how much the probability
  changes on average: red inputs push this booking towards cancellation, blue ones towards a kept booking.

### Limitations
* Two Portuguese hotels, 2015 to 2017: patterns may differ for other hotels or today's booking behaviour.
* On future months the model is weaker (Task 03 time-based check: F1 about 0.65 instead of 0.73); retrain regularly.
* Booking changes, special requests and parking can change after the booking is made.
* Country and agent are strong predictors; they must not be used to treat guests unfairly.

### Project
Devixo Solutions · AI/ML Internship · **Task 04: End-to-End ML Application with Deployment** · Author: **Saba Ahmad**
Built with Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, Altair, Joblib and Streamlit.
""")
st.caption("Library versions used for training: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()))
footer()
