"""Predict page: enter one booking, choose a model, get the prediction with probability and explanation."""
import altair as alt
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # app/ folder, for "common"

from common import (ACTIONS, MONTHS, RISK_COLORS, explain_booking, footer, gauge, get_meta, get_models,
                    model_label, predict_bookings, risk_band, setup_page)

setup_page("Predict", "🔮")
models, _ = get_models()
meta = get_meta()
cats, d = meta["category_values"], meta["defaults"]

# Example bookings to start from ----------------------------------------------------------------
EXAMPLES = {
    "Most common values (every field at its most frequent value)": {},
    "High-risk example (long lead time, online agent, no requests)": {
        "lead_time": 260, "market_segment": "Online TA", "distribution_channel": "TA/TO", "country": "PRT",
        "agent_id": "9", "special_requests": 0, "parking_spaces": 0, "deposit_type": "No Deposit",
        "customer_type": "Transient", "arrival_date_month": "August", "average_daily_rate": 135.0},
    "Low-risk example (short notice, foreign guest, special requests)": {
        "lead_time": 21, "market_segment": "Online TA", "distribution_channel": "TA/TO", "country": "GBR",
        "agent_id": "240", "special_requests": 2, "parking_spaces": 0, "hotel_type": "Resort Hotel",
        "arrival_date_month": "May", "customer_type": "Transient"},
    "Very safe example (direct repeat guest with parking)": {
        "lead_time": 6, "market_segment": "Direct", "distribution_channel": "Direct", "country": "GBR",
        "agent_id": "0", "special_requests": 2, "parking_spaces": 1, "is_repeated_guest": 1,
        "previous_bookings_kept": 2, "hotel_type": "Resort Hotel", "customer_type": "Transient"},
    "Non-refundable group booking": {
        "lead_time": 180, "market_segment": "Groups", "distribution_channel": "TA/TO", "deposit_type": "Non Refund",
        "customer_type": "Transient", "country": "PRT", "agent_id": "1", "average_daily_rate": 75.0},
}

with st.sidebar:
    st.markdown("#### Model settings")
    keys = list(meta["models"])
    key = st.selectbox("Model", keys, index=keys.index(meta["best_model"]), format_func=lambda k: model_label(meta, k),
                       help="All five models were tuned; ★ marks the one with the best cross-validated F1.")
    info = meta["models"][key]
    use_custom = st.toggle("Custom decision threshold", value=False,
                           help="Lower = catch more cancellations (more false alarms). Higher = fewer false alarms.")
    threshold = st.slider("Threshold", 0.05, 0.95, float(info["threshold"]), 0.01, disabled=not use_custom) \
        if use_custom else float(info["threshold"])
    st.caption(f"Test F1 {info['test_metrics']['F1 score']:.3f} · ROC-AUC {info['test_metrics']['ROC-AUC']:.3f} · "
               f"tuned threshold {info['threshold']}")

st.title("🔮 Predict a Booking")
st.markdown("Fill in the booking details and click **Predict cancellation risk**. "
            "Every field has a typical value, so you can change only what you know.")

example = st.selectbox("Start from", list(EXAMPLES))
v = {**d, **EXAMPLES[example]}
k = list(EXAMPLES).index(example)          # widget keys change with the example, so the form resets


def idx(options, value):
    value = str(value)
    return options.index(value) if value in options else 0


with st.form("booking_form"):
    t1, t2, t3, t4 = st.tabs(["🗓️ Stay", "👪 Guests & room", "🧾 Booking channel", "⭐ History & requests"])
    with t1:
        c1, c2, c3 = st.columns(3)
        hotel = c1.selectbox("Hotel", cats["hotel_type"], idx(cats["hotel_type"], v["hotel_type"]), key=f"h{k}")
        month = c2.selectbox("Arrival month", MONTHS, MONTHS.index(v["arrival_date_month"]), key=f"m{k}")
        day = c3.slider("Arrival day of month", 1, 31, int(v["arrival_date_day_of_month"]), key=f"d{k}")
        c4, c5, c6 = st.columns(3)
        lead_time = c4.number_input("Lead time (days between booking and arrival)", 0, 750, int(v["lead_time"]),
                                    key=f"lt{k}")
        weekend_nights = c5.number_input("Weekend nights (Sat/Sun)", 0, 20, int(v["weekend_nights"]), key=f"wn{k}")
        week_nights = c6.number_input("Week nights (Mon-Fri)", 0, 50, int(v["week_nights"]), key=f"wk{k}")
    with t2:
        c1, c2, c3 = st.columns(3)
        adults = c1.number_input("Adults", 1, 10, int(v["adults"]), key=f"a{k}")
        children = c2.number_input("Children", 0, 10, int(v["children"]), key=f"c{k}")
        babies = c3.number_input("Babies", 0, 5, int(v["babies"]), key=f"b{k}")
        c4, c5, c6 = st.columns(3)
        adr = c4.number_input("Average daily rate (€ per night)", 0.0, 600.0, float(v["average_daily_rate"]), 5.0,
                              key=f"adr{k}")
        room = c5.selectbox("Reserved room type", cats["reserved_room_type"],
                            idx(cats["reserved_room_type"], v["reserved_room_type"]), key=f"r{k}")
        meal = c6.selectbox("Meal plan", cats["meal_plan"], idx(cats["meal_plan"], v["meal_plan"]), key=f"ml{k}",
                            help="BB = bed & breakfast, HB = half board, FB = full board, SC = no meal")
    with t3:
        c1, c2, c3 = st.columns(3)
        segment = c1.selectbox("Market segment", cats["market_segment"],
                               idx(cats["market_segment"], v["market_segment"]), key=f"s{k}")
        channel = c2.selectbox("Distribution channel", cats["distribution_channel"],
                               idx(cats["distribution_channel"], v["distribution_channel"]), key=f"ch{k}")
        customer = c3.selectbox("Customer type", cats["customer_type"],
                                idx(cats["customer_type"], v["customer_type"]), key=f"ct{k}")
        c4, c5, c6 = st.columns(3)
        deposit = c4.selectbox("Deposit type", cats["deposit_type"], idx(cats["deposit_type"], v["deposit_type"]),
                               key=f"dp{k}")
        country = c5.selectbox("Guest country (ISO code)", cats["country"], idx(cats["country"], v["country"]),
                               key=f"co{k}")
        agent = c6.selectbox("Travel agent ID (0 = no agent)", cats["agent_id"], idx(cats["agent_id"], v["agent_id"]),
                             key=f"ag{k}")
        company = st.checkbox("Booked through a company", bool(v["company_id"]), key=f"cp{k}")
    with t4:
        c1, c2, c3 = st.columns(3)
        special = c1.number_input("Special requests", 0, 5, int(v["special_requests"]), key=f"sr{k}")
        parking = c2.number_input("Car parking spaces", 0, 3, int(v["parking_spaces"]), key=f"p{k}")
        changes = c3.number_input("Booking changes so far", 0, 20, int(v["booking_changes"]), key=f"bc{k}")
        c4, c5, c6 = st.columns(3)
        prev_cancel = c4.number_input("Previous cancellations", 0, 30, int(v["previous_cancellations"]), key=f"pc{k}")
        prev_kept = c5.number_input("Previous bookings kept", 0, 80, int(v["previous_bookings_kept"]), key=f"pk{k}")
        waiting = c6.number_input("Days on waiting list", 0, 400, int(v["waiting_list_days"]), key=f"wl{k}")
        repeated = st.checkbox("Repeated guest (stayed before)", bool(v["is_repeated_guest"]), key=f"rg{k}")
    submitted = st.form_submit_button("🔮 Predict cancellation risk", type="primary", width="stretch")

if submitted:
    if weekend_nights + week_nights == 0:
        st.error("A booking needs at least one night. Please set weekend or week nights.")
        st.stop()
    year = 2017
    week = int(pd.Timestamp(year, MONTHS.index(month) + 1, min(day, 28)).isocalendar().week)
    st.session_state["booking"] = {
        **d, "hotel_type": hotel, "lead_time": lead_time, "arrival_date_year": year, "arrival_date_month": month,
        "arrival_date_week_number": week, "arrival_date_day_of_month": day, "weekend_nights": weekend_nights,
        "week_nights": week_nights, "adults": adults, "children": children, "babies": babies, "meal_plan": meal,
        "country": country, "market_segment": segment, "distribution_channel": channel,
        "is_repeated_guest": int(repeated), "previous_cancellations": prev_cancel, "previous_bookings_kept": prev_kept,
        "reserved_room_type": room, "booking_changes": changes, "deposit_type": deposit, "agent_id": agent,
        "company_id": int(company), "waiting_list_days": waiting, "customer_type": customer,
        "average_daily_rate": adr, "parking_spaces": parking, "special_requests": special}

booking = st.session_state.get("booking")
if booking is None:
    st.info("Enter the booking details above and click **Predict cancellation risk**.", icon="👆")
    footer()
    st.stop()

# Prediction -------------------------------------------------------------------------------------
model = models[key]
p, why = explain_booking(model, meta, booking)
band = risk_band(p)
will_cancel = p >= threshold
nights = booking["weekend_nights"] + booking["week_nights"]
value = booking["average_daily_rate"] * nights

st.divider()
st.subheader(f"Result · {info['name']}")
left, right = st.columns([1, 1.5])
with left:
    st.pyplot(gauge(p, threshold), width="stretch")
with right:
    m1, m2 = st.columns(2)
    m1.metric("Probability of cancellation", f"{p:.1%}")
    m2.metric("Prediction", "CANCEL" if will_cancel else "STAY",
              delta=f"{p - threshold:+.1%} vs threshold", delta_color="inverse")
    m3, m4 = st.columns(2)
    m3.metric("Risk band", band, help="Low < 40% ≤ Medium < 70% ≤ High")
    m4.metric("Revenue at risk", f"€{value * p:,.0f}", help=f"Booking value €{value:,.0f} ({nights} nights × "
                                                             f"€{booking['average_daily_rate']:.0f}) × probability")
    st.markdown(f'<div class="risk-box" style="background:{RISK_COLORS[band]}"><b>Suggested action ({band} risk):</b> '
                f'{ACTIONS[band]}</div>', unsafe_allow_html=True)

st.markdown("#### Why this prediction?")
st.caption("Each bar shows how much this booking's value of an input moves the probability compared with real bookings: "
           "the input is replaced by the values of 100 random training bookings (everything else unchanged) and the "
           "booking is scored again. Red pushes towards cancellation, blue towards a kept booking.")
top = why[why["effect"].abs() > 0.005].head(10).copy()
if top.empty:
    st.write("This booking is very close to a typical booking: no single input changes the prediction much.")
else:
    top["direction"] = ["raises risk" if e > 0 else "lowers risk" for e in top["effect"]]
    top["shown"] = top["value"].astype(str)
    top["typical"] = top["typical_value"].astype(str)
    top["effect_pct"] = top["effect"] * 100
    chart = alt.Chart(top).mark_bar().encode(
        x=alt.X("effect_pct:Q", title="Change in probability (percentage points)"),
        y=alt.Y("label:N", sort=list(top["label"]), title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises risk", "lowers risk"],
                                                       range=["#C44E52", "#4C72B0"]), legend=alt.Legend(title=None)),
        tooltip=[alt.Tooltip("label:N", title="Input"), alt.Tooltip("shown:N", title="This booking"),
                 alt.Tooltip("typical:N", title="Most common"), alt.Tooltip("effect_pct:Q", title="Effect (pp)", format="+.1f")],
    ).properties(height=max(170, 34 * len(top)))
    c1, c2 = st.columns([1.6, 1])
    c1.altair_chart(chart, width="stretch")
    with c2:
        st.markdown("**In words**")
        for _, r in top.head(4).iterrows():
            verb = "raises" if r["effect"] > 0 else "lowers"
            st.markdown(f"- **{r['label']} = {r['value']}** {verb} the risk by **{abs(r['effect']) * 100:.1f} pp** "
                        f"(most common: {r['typical_value']})")

st.markdown("#### What do the other models say?")
rows = []
for k2, m in models.items():
    p2 = float(predict_bookings(m, meta, [booking], key=k2)["cancel_probability"].iloc[0])
    t2 = meta["models"][k2]["threshold"]
    rows.append({"Model": model_label(meta, k2), "Probability": p2, "Threshold": t2,
                 "Prediction": "Cancel" if p2 >= t2 else "Stay", "Test F1": meta["models"][k2]["test_metrics"]["F1 score"]})
cmp = pd.DataFrame(rows)
c1, c2 = st.columns([1.2, 1])
c1.dataframe(cmp.style.format({"Probability": "{:.1%}", "Threshold": "{:.3f}", "Test F1": "{:.3f}"}),
             hide_index=True, width="stretch")
votes = (cmp["Prediction"] == "Cancel").sum()
c2.altair_chart(alt.Chart(cmp).mark_bar().encode(
    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    y=alt.Y("Model:N", sort="-x", title=None),
    color=alt.Color("Prediction:N", scale=alt.Scale(domain=["Cancel", "Stay"], range=["#C44E52", "#55A868"])),
    tooltip=["Model", alt.Tooltip("Probability:Q", format=".1%"), "Prediction"]).properties(height=190),
    width="stretch")
c2.caption(f"{votes} of {len(cmp)} models predict a cancellation.")

with st.expander("Booking details sent to the model"):
    st.dataframe(pd.DataFrame([booking]).T.rename(columns={0: "value"}).astype(str), width="stretch")
footer()
