"""
Hotel Booking Cancellation Prediction System: Streamlit app (home page)
Devixo Solutions · AI/ML Internship · Task 04 · Saba Ahmad

Run from the project root:   streamlit run app/Home.py
"""
import streamlit as st

from common import footer, get_meta, setup_page

setup_page("Home")
meta = get_meta()
best = meta["models"][meta["best_model"]]
ds = meta["dataset"]

st.title("🏨 Hotel Booking Cancellation Prediction System")
st.markdown(
    "Predict, **at the moment a booking is made**, how likely it is to be cancelled, so the hotel can ask for a deposit, "
    "send a reminder or plan controlled overbooking instead of losing revenue on an empty room. "
    "The models were trained on **real bookings** of a city hotel in Lisbon and a resort hotel in the Algarve.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Bookings analysed", f"{ds['clean_rows']:,}", help=f"{ds['raw_rows']:,} raw rows before cleaning")
c2.metric("Cancellation rate", f"{ds['cancel_rate']:.1%}")
c3.metric("Models compared", f"{len(meta['models'])}", help="All tuned with GridSearchCV or RandomizedSearchCV")
c4.metric(f"Best model F1", f"{best['test_metrics']['F1 score']:.3f}", help=best["name"])
c5.metric("Best model ROC-AUC", f"{best['test_metrics']['ROC-AUC']:.3f}")

st.subheader("What you can do")
pages = [
    ("pages/1_🔮_Predict.py", "🔮 Predict a booking",
     "Enter the booking details, pick a model and get the probability of cancellation, the risk band, "
     "a suggested action and the reasons behind the prediction."),
    ("pages/2_📂_Batch_Scoring.py", "📂 Batch scoring",
     "Upload a CSV with many bookings, score them all at once and download the results."),
    ("pages/3_📊_Data_Explorer.py", "📊 Data explorer",
     "Filter 86,628 real bookings and explore cancellations by month, lead time, segment, deposit and country."),
    ("pages/4_📈_Model_Performance.py", "📈 Model performance",
     "Compare all five models before and after tuning, move the decision threshold and see feature importance."),
]
cols = st.columns(4)
for col, (page, title, text) in zip(cols, pages):
    with col:
        st.markdown(f'<div class="card"><h4>{title}</h4><span class="small-muted">{text}</span></div>',
                    unsafe_allow_html=True)
        st.page_link(page, label=f"Open {title.split(' ', 1)[1].lower()}", icon="➡️")

st.subheader("How it works")
st.markdown(f"""
1. **Data processing:** {ds['raw_rows']:,} raw bookings → {ds['clean_rows']:,} after fixing missing values and removing duplicates,
   invalid rows and leakage columns; outliers capped at the 99th percentile; 22 engineered features; one-hot, target encoding and scaling.
2. **Model development:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting (HistGB) and XGBoost, each tuned with
   GridSearchCV or RandomizedSearchCV on the training set.
3. **Selection:** the best model by cross-validated F1 is **{best['name']}** (decision threshold {best['threshold']}):
   accuracy {best['test_metrics']['Accuracy']:.1%}, precision {best['test_metrics']['Precision']:.3f},
   recall {best['test_metrics']['Recall']:.3f} on {ds['test_rows']:,} unseen bookings.
4. **Application:** the saved pipelines (Joblib/Pickle) take the raw booking details you enter and do all preprocessing themselves.
""")
st.info("Use the sidebar to move between pages. The prediction page starts from example bookings you can change.", icon="💡")
footer()
