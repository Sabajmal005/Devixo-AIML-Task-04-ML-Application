"""
Load the saved models and score / explain bookings. Used by the notebook, the CLI and the Streamlit app.

Command line (from the project root):
    python -m src.predict --input new_bookings.csv --output scored.csv [--model random_forest]
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models"

# Inputs a user can change in the app, with readable labels (used for explanations).
EXPLAIN_LABELS = {
    "lead_time": "Lead time", "deposit_type": "Deposit type", "market_segment": "Market segment",
    "distribution_channel": "Distribution channel", "customer_type": "Customer type",
    "country": "Country", "agent_id": "Travel agent", "special_requests": "Special requests",
    "parking_spaces": "Parking spaces", "previous_cancellations": "Previous cancellations",
    "previous_bookings_kept": "Previous bookings kept", "booking_changes": "Booking changes",
    "average_daily_rate": "Daily rate (ADR)", "arrival_date_month": "Arrival month",
    "hotel_type": "Hotel", "weekend_nights": "Weekend nights", "week_nights": "Week nights",
    "adults": "Adults", "children": "Children", "meal_plan": "Meal plan",
    "reserved_room_type": "Room type", "is_repeated_guest": "Repeated guest",
    "company_id": "Booked through company", "waiting_list_days": "Days on waiting list",
}

ACTIONS = {
    "High": "Ask for a deposit or prepayment, send a personal reminder before arrival, and count this room "
            "in the controlled-overbooking plan.",
    "Medium": "Send a confirmation email a few weeks before arrival and offer an add-on (breakfast, parking, "
              "late check-out) to raise commitment.",
    "Low": "No action needed: this booking looks committed. Treat it as a normal confirmed stay.",
}


def load_metadata(model_dir=DEFAULT_MODEL_DIR):
    return json.loads((Path(model_dir) / "model_metadata.json").read_text())


def load_model(key=None, model_dir=DEFAULT_MODEL_DIR, use_pickle=False):
    """Return (pipeline, metadata). key=None loads the final (best) model."""
    model_dir = Path(model_dir)
    meta = load_metadata(model_dir)
    if key is None:
        path = model_dir / meta["final_model_files"]["pickle" if use_pickle else "joblib"]
    else:
        path = model_dir / meta["models"][key]["file"]
    if use_pickle:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f), meta
    return joblib.load(path), meta


def load_all_models(model_dir=DEFAULT_MODEL_DIR):
    """Return ({key: pipeline}, metadata) for every saved tuned model."""
    meta = load_metadata(model_dir)
    return {k: joblib.load(Path(model_dir) / v["file"]) for k, v in meta["models"].items()}, meta


def risk_band(p):
    return "High" if p >= 0.7 else "Medium" if p >= 0.4 else "Low"


def prepare(meta, bookings):
    """Complete missing columns with typical values and fix types, in the training column order."""
    df = pd.DataFrame(bookings).copy()
    for col in meta["input_columns"]:
        if col not in df:
            df[col] = meta["defaults"][col]
    df["agent_id"] = df["agent_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    return df


def predict_bookings(model, meta, bookings, threshold=None, key=None):
    """Add cancel_probability, prediction and risk_band columns."""
    if threshold is None:
        k = key or meta["best_model"]
        threshold = meta["models"][k]["threshold"]
    df = prepare(meta, bookings)
    proba = model.predict_proba(df[meta["input_columns"]])[:, 1]
    df["cancel_probability"] = proba.round(4)
    df["prediction"] = (proba >= threshold).astype(int)
    df["risk_band"] = [risk_band(p) for p in proba]
    return df


def load_background(model_dir=DEFAULT_MODEL_DIR):
    """100 random training bookings used as the comparison group for explanations (saved by the notebook)."""
    path = Path(model_dir) / "explain_background.csv"
    return pd.read_csv(path, dtype={"agent_id": str}) if path.exists() else None


def explain_booking(model, meta, booking, background=None, features=None):
    """Model-agnostic local explanation for ONE booking (a simple form of a Shapley-style "marginal effect").

    For each input, its value is replaced by the values of 100 real training bookings (the other inputs stay
    as entered) and the booking is scored again; effect = p(booking) - average p(with the other values).
    A positive effect means this booking's value of the input pushes it towards cancellation compared with
    typical bookings. All variants are scored in one predict_proba call (milliseconds for most models).
    If no background sample is available, the most frequent / median value is used instead.
    """
    features = features or [f for f in EXPLAIN_LABELS if f in meta["input_columns"]]
    cols = meta["input_columns"]
    base = prepare(meta, [booking])[cols]
    if background is None:
        background = load_background()
    if background is None:
        background = pd.DataFrame([meta["reference_values"]])
    bg = prepare(meta, background)[cols].reset_index(drop=True)
    n = len(bg)
    parts = [base]
    for f in features:
        v = pd.concat([base] * n, ignore_index=True)
        v[f] = bg[f].values
        parts.append(v)
    batch = pd.concat(parts, ignore_index=True)
    batch["agent_id"] = batch["agent_id"].astype(str)
    proba = model.predict_proba(batch)[:, 1]
    p0 = float(proba[0])
    rows = []
    for i, f in enumerate(features):
        others = proba[1 + i * n: 1 + (i + 1) * n]
        typical = meta["reference_values"][f]
        rows.append({"feature": f, "label": EXPLAIN_LABELS.get(f, f), "value": base[f].iloc[0],
                     "typical_value": typical, "effect": p0 - float(others.mean())})
    out = pd.DataFrame(rows)
    out = out.reindex(out["effect"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return p0, out


def main():
    parser = argparse.ArgumentParser(description="Predict hotel booking cancellations")
    parser.add_argument("--input", required=True, help="CSV file with booking rows")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--model", default=None, help="model key (default: the final best model)")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    model, meta = load_model(args.model, args.model_dir)
    scored = predict_bookings(model, meta, pd.read_csv(args.input), key=args.model)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} bookings -> {args.output}  "
          f"({scored['prediction'].mean():.1%} predicted to cancel)")


if __name__ == "__main__":
    main()
