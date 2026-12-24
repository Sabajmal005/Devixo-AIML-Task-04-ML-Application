"""
Shared helpers for every page of the Streamlit app: paths, cached loading of the models and data,
styling and small chart helpers.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Wedge

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))          # makes the src package importable (needed to unpickle the models)

from src.predict import (ACTIONS, EXPLAIN_LABELS, explain_booking, load_all_models,  # noqa: E402
                         load_metadata, predict_bookings, risk_band)

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
DATA_PATH = ROOT / "dataset" / "hotel_bookings_cleaned.csv.gz"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
BLUE, RED, GREEN, AMBER, GREY = "#4C72B0", "#C44E52", "#55A868", "#DD8452", "#8C8C8C"
RISK_COLORS = {"Low": GREEN, "Medium": AMBER, "High": RED}
FOOTER = "Devixo Solutions · AI/ML Internship · Task 04 · Saba Ahmad"

CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {background: #F5F7FB; border: 1px solid #E3E8F0; border-radius: 10px; padding: 10px 14px;}
.card {background: #F5F7FB; border: 1px solid #E3E8F0; border-radius: 12px; padding: 16px 18px; height: 100%;}
.card h4 {margin: 0 0 6px 0;}
.risk-box {border-radius: 12px; padding: 14px 18px; color: white; font-size: 1.05rem;}
.small-muted {color: #6B7280; font-size: 0.85rem;}
</style>
"""


def setup_page(title, icon="🏨"):
    st.set_page_config(page_title=f"{title} · Hotel Cancellation Predictor", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 🏨 Hotel Cancellation Predictor")
        st.caption(FOOTER)


@st.cache_resource(show_spinner="Loading the trained models…")
def get_models():
    """All five tuned pipelines and the metadata (loaded once per server process)."""
    return load_all_models(MODEL_DIR)


@st.cache_data
def get_meta():
    return load_metadata(MODEL_DIR)


@st.cache_data(show_spinner="Loading the dataset…")
def get_data():
    df = pd.read_csv(DATA_PATH)
    df["arrival_month_num"] = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["arrival_period"] = pd.to_datetime(dict(year=df["arrival_date_year"], month=df["arrival_month_num"], day=1))
    df["total_nights"] = df["weekend_nights"] + df["week_nights"]
    df["status"] = np.where(df["is_canceled"] == 1, "Cancelled", "Kept")
    return df


@st.cache_data
def get_csv(name, **kw):
    return pd.read_csv(RESULTS_DIR / name, **kw)


def model_label(meta, key):
    star = " ★ best" if key == meta["best_model"] else ""
    return meta["models"][key]["name"] + star


def gauge(p, threshold):
    """Semi-circular gauge of the cancellation probability with Low / Medium / High zones."""
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for lo, hi, c in [(0, 0.4, GREEN), (0.4, 0.7, AMBER), (0.7, 1.0, RED)]:
        ax.add_patch(Wedge((0, 0), 1, 180 - hi * 180, 180 - lo * 180, width=0.28, color=c, alpha=0.85))
    ang = np.pi * (1 - p)
    ax.plot([0, 0.78 * np.cos(ang)], [0, 0.78 * np.sin(ang)], color="#1F2937", lw=3.5, solid_capstyle="round")
    ax.add_patch(plt.Circle((0, 0), 0.06, color="#1F2937"))
    t = np.pi * (1 - threshold)
    ax.plot([0.68 * np.cos(t), 1.04 * np.cos(t)], [0.68 * np.sin(t), 1.04 * np.sin(t)], color="black", ls="--", lw=1.2)
    ax.text(1.06 * np.cos(t), 1.06 * np.sin(t) + 0.03, f"threshold {threshold:.2f}", fontsize=7.5,
            ha="center", va="bottom")
    ax.text(0, -0.2, f"{p:.0%}", ha="center", va="center", fontsize=24, fontweight="bold", color="#1F2937")
    for v, lab in [(0, "0%"), (0.4, "40%"), (0.7, "70%"), (1, "100%")]:
        a = np.pi * (1 - v)
        ax.text(1.16 * np.cos(a), 1.16 * np.sin(a) - 0.04, lab, ha="center", fontsize=7, color="#6B7280")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.38, 1.25)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    return fig


def footer():
    st.divider()
    st.caption(f"{FOOTER} · Data: Hotel Booking Demand (Antonio, Almeida & Nunes, Data in Brief, 2019; Kaggle)")
