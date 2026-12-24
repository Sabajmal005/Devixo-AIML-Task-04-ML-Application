"""Batch scoring page: upload a CSV of bookings, score all of them, download the results."""
import io

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # app/ folder, for "common"

from common import footer, get_data, get_meta, get_models, model_label, predict_bookings, setup_page

setup_page("Batch Scoring", "📂")
models, _ = get_models()
meta = get_meta()

with st.sidebar:
    st.markdown("#### Model settings")
    keys = list(meta["models"])
    key = st.selectbox("Model", keys, index=keys.index(meta["best_model"]), format_func=lambda k: model_label(meta, k))
    threshold = st.slider("Decision threshold", 0.05, 0.95, float(meta["models"][key]["threshold"]), 0.01)

st.title("📂 Batch Scoring")
st.markdown("Score many bookings at once, for example tomorrow's new reservations exported from the hotel system. "
            "The CSV needs the booking columns listed below; any missing column is filled with a typical value.")


@st.cache_data
def sample_csv(n=200):
    df = get_data()
    return df.sample(n, random_state=7)[meta["input_columns"] + ["is_canceled"]].to_csv(index=False).encode()


c1, c2 = st.columns([1, 2])
c1.download_button("⬇️ Download a sample CSV (200 real bookings)", sample_csv(), "sample_bookings.csv", "text/csv",
                   width="stretch")
with c2.expander("Expected columns"):
    st.code(", ".join(meta["input_columns"]), language=None)

source = st.radio("Bookings to score", ["Upload a CSV file", "Use the sample file"], horizontal=True)
data = None
if source == "Upload a CSV file":
    up = st.file_uploader("Bookings CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
else:
    data = pd.read_csv(io.BytesIO(sample_csv()))

if data is None:
    st.info("Upload a CSV file or choose the sample file to start.", icon="👆")
    footer()
    st.stop()

if len(data) > 50_000:
    st.warning("Only the first 50,000 rows are scored.")
    data = data.head(50_000)

scored = predict_bookings(models[key], meta, data, threshold=threshold)
nights = scored["weekend_nights"] + scored["week_nights"]
scored["revenue_at_risk"] = (scored["average_daily_rate"] * nights * scored["cancel_probability"]).round(2)

st.subheader(f"Results · {meta['models'][key]['name']} · threshold {threshold:.2f}")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Bookings scored", f"{len(scored):,}")
m2.metric("Predicted to cancel", f"{scored['prediction'].sum():,}", f"{scored['prediction'].mean():.1%}",
          delta_color="off")
m3.metric("Expected cancellations", f"{scored['cancel_probability'].sum():,.0f}", help="Sum of the probabilities")
m4.metric("Revenue at risk", f"€{scored['revenue_at_risk'].sum():,.0f}")

if "is_canceled" in scored:
    y, pr, pb = scored["is_canceled"], scored["prediction"], scored["cancel_probability"]
    st.markdown("**The file contains the real outcome (`is_canceled`), so the predictions can be checked:**")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric("Accuracy", f"{accuracy_score(y, pr):.3f}")
    a2.metric("Precision", f"{precision_score(y, pr, zero_division=0):.3f}")
    a3.metric("Recall", f"{recall_score(y, pr, zero_division=0):.3f}")
    a4.metric("F1 score", f"{f1_score(y, pr, zero_division=0):.3f}")
    a5.metric("ROC-AUC", f"{roc_auc_score(y, pb):.3f}" if y.nunique() == 2 else "n/a")

c1, c2 = st.columns([1.4, 1])
hist = alt.Chart(scored).mark_bar().encode(
    x=alt.X("cancel_probability:Q", bin=alt.Bin(maxbins=25), title="Probability of cancellation"),
    y=alt.Y("count():Q", title="Bookings"),
    color=alt.Color("risk_band:N", scale=alt.Scale(domain=["Low", "Medium", "High"],
                                                   range=["#55A868", "#DD8452", "#C44E52"]), title="Risk band"))
rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[5, 4], color="black").encode(x="t:Q")
c1.altair_chart((hist + rule).properties(height=280, title="Distribution of predicted probabilities"),
                width="stretch")
bands = scored["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
c2.altair_chart(alt.Chart(bands.reset_index().rename(columns={"risk_band": "band", "count": "n"})).mark_arc(
    innerRadius=55).encode(theta="n:Q", color=alt.Color("band:N", scale=alt.Scale(
        domain=["Low", "Medium", "High"], range=["#55A868", "#DD8452", "#C44E52"]), title="Risk band"),
    tooltip=["band", "n"]).properties(height=280, title="Bookings by risk band"), width="stretch")

st.markdown("**Highest-risk bookings first**")
front = ["cancel_probability", "prediction", "risk_band", "revenue_at_risk"]
view = scored[front + [c for c in scored.columns if c not in front]].sort_values("cancel_probability", ascending=False)
st.dataframe(view.head(500).style.format({"cancel_probability": "{:.1%}", "revenue_at_risk": "€{:,.0f}"})
             .background_gradient(subset=["cancel_probability"], cmap="RdYlGn_r", vmin=0, vmax=1),
             width="stretch", height=380)
st.download_button("⬇️ Download all predictions (CSV)", view.to_csv(index=False).encode(), "predictions.csv",
                   "text/csv", type="primary")
footer()
