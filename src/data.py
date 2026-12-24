"""
Data loading and cleaning (Part 1: load a real-world dataset, handle missing values, remove duplicates).

The cleaning rules were justified in Task 01 and reused in Tasks 02 and 03, so the cleaned data is
directly comparable across all four tasks.
"""
from pathlib import Path

import pandas as pd

TARGET = "is_canceled"

# Columns that are only known after the booking outcome (they would leak the answer).
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date", "assigned_room_type"]

RENAME = {
    "hotel": "hotel_type", "stays_in_weekend_nights": "weekend_nights",
    "stays_in_week_nights": "week_nights", "meal": "meal_plan",
    "previous_bookings_not_canceled": "previous_bookings_kept", "agent": "agent_id",
    "company": "company_id", "days_in_waiting_list": "waiting_list_days",
    "adr": "average_daily_rate", "required_car_parking_spaces": "parking_spaces",
    "total_of_special_requests": "special_requests",
}


def load_raw(path):
    """Read the Kaggle CSV. The text NULL (used by agent and company) is treated as missing."""
    return pd.read_csv(Path(path), na_values=["NULL", "NA", ""])


def clean_data(raw, verbose=True):
    """Return a cleaned copy of the raw bookings and a dict that documents every step."""
    df = raw.copy()
    log = {"raw_shape": df.shape}

    # 1. Missing values ---------------------------------------------------------------
    missing = df.isna().sum()
    log["missing_before"] = missing[missing > 0].sort_values(ascending=False).to_dict()
    # company is 94% empty: keep only the information "booked through a company" (engineered
    # later as booked_by_company) instead of the ID itself.
    df["company"] = df["company"].notna().astype(int)
    df["agent"] = df["agent"].fillna(0)                      # missing agent = booked without agent
    df["country"] = df["country"].fillna("Unknown")
    df["children"] = df["children"].fillna(df["children"].mode()[0])
    log["missing_after"] = int(df.isna().sum().sum())

    # 2. Duplicates ---------------------------------------------------------------------
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplicates_removed"] = n_dup

    # 3. Names, types and invalid values (Task 01 rules) -----------------------------
    df = df.rename(columns=RENAME)
    df["children"] = df["children"].astype(int)
    df["agent_id"] = df["agent_id"].astype(int).astype(str)   # an ID code, not a quantity
    nights = df["weekend_nights"] + df["week_nights"]
    guests = df["adults"] + df["children"] + df["babies"]
    invalid = ((df["average_daily_rate"] < 0) | (df["average_daily_rate"] > 5000) |
               (guests == 0) | (nights == 0) |
               (df["market_segment"] == "Undefined") | (df["distribution_channel"] == "Undefined"))
    log["invalid_removed"] = int(invalid.sum())
    df = df.loc[~invalid].reset_index(drop=True)
    df["meal_plan"] = df["meal_plan"].replace("Undefined", "SC")

    # 4. Leakage ------------------------------------------------------------------------
    df = df.drop(columns=LEAKAGE_COLUMNS)
    log["leakage_dropped"] = LEAKAGE_COLUMNS
    log["clean_shape"] = df.shape

    if verbose:
        print(f"Raw shape:              {log['raw_shape']}")
        print(f"Missing values fixed:   {log['missing_before']}")
        print(f"Duplicates removed:     {n_dup:,}")
        print(f"Invalid rows removed:   {log['invalid_removed']:,}")
        print(f"Leakage columns dropped: {LEAKAGE_COLUMNS}")
        print(f"Clean shape:            {log['clean_shape']}")
    return df, log
