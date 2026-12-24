"""Data visualization page: filter the cleaned bookings and explore what drives cancellations."""
import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # app/ folder, for "common"

from common import MONTHS, footer, get_data, setup_page

setup_page("Data Explorer", "📊")
df = get_data()

with st.sidebar:
    st.markdown("#### Filters")
    hotels = st.multiselect("Hotel", sorted(df["hotel_type"].unique()), default=sorted(df["hotel_type"].unique()))
    years = st.multiselect("Arrival year", sorted(df["arrival_date_year"].unique()),
                           default=sorted(df["arrival_date_year"].unique()))
    segs = st.multiselect("Market segment", sorted(df["market_segment"].unique()),
                          default=sorted(df["market_segment"].unique()))
    deps = st.multiselect("Deposit type", sorted(df["deposit_type"].unique()),
                          default=sorted(df["deposit_type"].unique()))
    lt = st.slider("Lead time (days)", 0, int(df["lead_time"].max()), (0, int(df["lead_time"].max())))

f = df[df["hotel_type"].isin(hotels) & df["arrival_date_year"].isin(years) & df["market_segment"].isin(segs)
       & df["deposit_type"].isin(deps) & df["lead_time"].between(*lt)]

st.title("📊 Data Explorer")
st.markdown("Explore the **86,628 cleaned bookings** the models were trained on. Use the filters in the sidebar; every "
            "chart and number updates. Hover over a chart for exact values.")
if f.empty:
    st.warning("No bookings match these filters.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Bookings", f"{len(f):,}")
k2.metric("Cancellation rate", f"{f['is_canceled'].mean():.1%}",
          f"{(f['is_canceled'].mean() - df['is_canceled'].mean()) * 100:+.1f} pp vs all", delta_color="inverse")
k3.metric("Average daily rate", f"€{f['average_daily_rate'].mean():.0f}")
k4.metric("Median lead time", f"{f['lead_time'].median():.0f} days")
k5.metric("Cancelled room revenue", f"€{(f['average_daily_rate'] * f['total_nights'] * f['is_canceled']).sum() / 1e6:.2f} M")

COLORS = alt.Scale(domain=["Kept", "Cancelled"], range=["#4C72B0", "#C44E52"])


def rate_by(col, sort=None, top=None, min_n=30):
    g = f.groupby(col).agg(bookings=("is_canceled", "size"), rate=("is_canceled", "mean")).reset_index()
    g = g[g["bookings"] >= min_n]
    if top:
        g = g.nlargest(top, "bookings")
    return alt.Chart(g).mark_bar(color="#C44E52").encode(
        x=alt.X("rate:Q", title="Cancellation rate", axis=alt.Axis(format="%")),
        y=alt.Y(f"{col}:N", sort=sort or "-x", title=None),
        tooltip=[col, alt.Tooltip("bookings:Q", format=","), alt.Tooltip("rate:Q", format=".1%")])


tab1, tab2, tab3, tab4, tab5 = st.tabs(["📅 Over time", "⏱️ Lead time & price", "🧾 Segments & deposits",
                                        "🌍 Countries", "🔗 Correlations & data"])
with tab1:
    monthly = f.groupby(["arrival_period", "hotel_type"]).agg(bookings=("is_canceled", "size"),
                                                              rate=("is_canceled", "mean")).reset_index()
    st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(
        x=alt.X("arrival_period:T", title="Arrival month"), y=alt.Y("bookings:Q", title="Bookings"),
        color=alt.Color("hotel_type:N", title="Hotel"),
        tooltip=[alt.Tooltip("arrival_period:T", format="%b %Y"), "hotel_type", "bookings",
                 alt.Tooltip("rate:Q", format=".1%", title="cancel rate")]).properties(
        height=300, title="Bookings per arrival month"), width="stretch")
    by_m = f.groupby("arrival_date_month").agg(rate=("is_canceled", "mean"), adr=("average_daily_rate", "mean"),
                                               bookings=("is_canceled", "size")).reindex(MONTHS).dropna().reset_index()
    c1, c2 = st.columns(2)
    c1.altair_chart(alt.Chart(by_m).mark_bar(color="#C44E52").encode(
        x=alt.X("arrival_date_month:N", sort=MONTHS, title=None), y=alt.Y("rate:Q", axis=alt.Axis(format="%"),
                                                                           title="Cancellation rate"),
        tooltip=["arrival_date_month", alt.Tooltip("rate:Q", format=".1%"), "bookings"]).properties(
        height=280, title="Cancellation rate by arrival month"), width="stretch")
    c2.altair_chart(alt.Chart(by_m).mark_line(point=True, color="#4C72B0").encode(
        x=alt.X("arrival_date_month:N", sort=MONTHS, title=None), y=alt.Y("adr:Q", title="Average daily rate (€)"),
        tooltip=["arrival_date_month", alt.Tooltip("adr:Q", format=".1f")]).properties(
        height=280, title="Average price by arrival month"), width="stretch")

with tab2:
    c1, c2 = st.columns(2)
    lt_bins = (f.loc[f["lead_time"] <= 500, "lead_time"] // 20 * 20).rename("bin")
    hist = f.loc[lt_bins.index].assign(bin=lt_bins).groupby(["bin", "status"]).size().rename("bookings").reset_index()
    c1.altair_chart(alt.Chart(hist).mark_bar(opacity=0.75).encode(
        x=alt.X("bin:O", title="Lead time (days, 20-day bins)", axis=alt.Axis(values=list(range(0, 501, 60)), labelAngle=0)),
        y=alt.Y("bookings:Q", stack=None, title="Bookings"),
        color=alt.Color("status:N", scale=COLORS, title=None),
        tooltip=["status", alt.Tooltip("bin:Q", title="from day"), "bookings"]).properties(
        height=300, title="Lead time by outcome"), width="stretch")
    bins = pd.cut(f["lead_time"], [-1, 7, 30, 90, 180, 365, 800],
                  labels=["0-7", "8-30", "31-90", "91-180", "181-365", "365+"])
    lb = f.groupby(bins, observed=True)["is_canceled"].agg(["mean", "size"]).reset_index().rename(
        columns={"lead_time": "lead", "mean": "rate", "size": "bookings"})
    c2.altair_chart(alt.Chart(lb).mark_bar(color="#C44E52").encode(
        x=alt.X("lead:N", sort=list(lb["lead"]), title="Lead time (days)"),
        y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title="Cancellation rate"),
        tooltip=["lead", alt.Tooltip("rate:Q", format=".1%"), "bookings"]).properties(
        height=300, title="The longer the lead time, the higher the risk"), width="stretch")
    q = (f[f["average_daily_rate"] <= 350].groupby(["arrival_date_month", "hotel_type"])["average_daily_rate"]
         .quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack().reset_index())
    q.columns = ["month", "hotel", "p5", "q1", "median", "q3", "p95"]
    base = alt.Chart(q).encode(x=alt.X("month:N", sort=MONTHS, title=None), xOffset="hotel:N",
                               color=alt.Color("hotel:N", title="Hotel"))
    tip = ["month", "hotel"] + [alt.Tooltip(c, format=".0f") for c in ["p5", "q1", "median", "q3", "p95"]]
    box = (base.mark_rule().encode(y=alt.Y("p5:Q", title="ADR (€)"), y2="p95:Q", tooltip=tip)
           + base.mark_bar(size=14).encode(y="q1:Q", y2="q3:Q", tooltip=tip)
           + base.mark_tick(color="white", size=14, thickness=2).encode(y="median:Q", tooltip=tip))
    st.altair_chart(box.properties(height=320, title="Price (average daily rate) by month and hotel: "
                                                     "box = middle 50%, line = 5th to 95th percentile"), width="stretch")

with tab3:
    c1, c2 = st.columns(2)
    c1.altair_chart(rate_by("market_segment").properties(height=260, title="Cancellation rate by market segment"),
                    width="stretch")
    c2.altair_chart(rate_by("deposit_type").properties(height=260, title="Cancellation rate by deposit type"),
                    width="stretch")
    c3, c4 = st.columns(2)
    c3.altair_chart(rate_by("customer_type").properties(height=220, title="Cancellation rate by customer type"),
                    width="stretch")
    req = f.groupby("special_requests")["is_canceled"].agg(["mean", "size"]).reset_index()
    c4.altair_chart(alt.Chart(req).mark_bar(color="#55A868").encode(
        x=alt.X("special_requests:O", title="Number of special requests"),
        y=alt.Y("mean:Q", axis=alt.Axis(format="%"), title="Cancellation rate"),
        tooltip=["special_requests", alt.Tooltip("mean:Q", format=".1%"), alt.Tooltip("size:Q", title="bookings")]
    ).properties(height=220, title="Special requests signal commitment"), width="stretch")

with tab4:
    top_n = st.slider("Number of countries", 5, 30, 15)
    g = f.groupby("country").agg(bookings=("is_canceled", "size"), rate=("is_canceled", "mean")).nlargest(
        top_n, "bookings").reset_index()
    base = alt.Chart(g).encode(y=alt.Y("country:N", sort="-x", title=None))
    c1, c2 = st.columns(2)
    c1.altair_chart(base.mark_bar(color="#4C72B0").encode(x=alt.X("bookings:Q", title="Bookings"),
                                                          tooltip=["country", "bookings"]).properties(
        height=24 * top_n, title="Bookings by guest country"), width="stretch")
    c2.altair_chart(base.mark_bar(color="#C44E52").encode(
        x=alt.X("rate:Q", axis=alt.Axis(format="%"), title="Cancellation rate"),
        tooltip=["country", alt.Tooltip("rate:Q", format=".1%")]).properties(
        height=24 * top_n, title="Cancellation rate by guest country"), width="stretch")
    st.caption("PRT = Portugal. Domestic bookings cancel far more often than foreign ones, a pattern found in Task 01.")

with tab5:
    num = ["is_canceled", "lead_time", "average_daily_rate", "total_nights", "adults", "children",
           "previous_cancellations", "previous_bookings_kept", "booking_changes", "parking_spaces",
           "special_requests", "waiting_list_days", "is_repeated_guest"]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    sns.heatmap(f[num].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7},
                cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation of numerical features (filtered data)", fontweight="bold")
    c1, c2 = st.columns([1.5, 1])
    c1.pyplot(fig, width="stretch")
    corr = f[num].corr()["is_canceled"].drop("is_canceled").sort_values()
    c2.markdown("**Correlation with cancellation**")
    c2.dataframe(corr.rename("r").to_frame().style.format("{:+.3f}").background_gradient(cmap="RdBu_r", vmin=-0.4,
                                                                                        vmax=0.4),
                 width="stretch", height=470)
    st.markdown("**Data sample**")
    st.dataframe(f.drop(columns=["arrival_period", "arrival_month_num", "status"]).head(300), width="stretch",
                 height=300)
    if st.button("Prepare the filtered data as CSV"):
        st.download_button("⬇️ Download the filtered data (CSV)", f.to_csv(index=False).encode(), "bookings_filtered.csv")
footer()
