"""
Retrain every model from the raw CSV without the notebook, using the tuned hyperparameters stored in
models/model_metadata.json (for example on newer data).

    python -m src.train                    # all five models
    python -m src.train --only xgboost     # one model
"""
import argparse
import json
import pickle
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import TARGET, clean_data, load_raw
from .models import make_model
from .pipeline import build_pipeline

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Retrain the hotel cancellation models")
    parser.add_argument("--data", default=str(ROOT / "dataset" / "hotel_bookings.csv"))
    parser.add_argument("--model-dir", default=str(ROOT / "models"))
    parser.add_argument("--only", default=None)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "model_metadata.json").read_text())
    df, _ = clean_data(load_raw(args.data), verbose=False)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    for key, info in meta["models"].items():
        if args.only and key != args.only:
            continue
        pipe = build_pipeline(make_model(key))
        pipe.set_params(**info["best_params"])
        pipe.fit(X_tr[meta["input_columns"]], y_tr)
        proba = pipe.predict_proba(X_te[meta["input_columns"]])[:, 1]
        pred = (proba >= info["threshold"]).astype(int)
        print(f"{info['name']:<28} acc {accuracy_score(y_te, pred):.3f} | prec {precision_score(y_te, pred):.3f} "
              f"| rec {recall_score(y_te, pred):.3f} | F1 {f1_score(y_te, pred):.3f} "
              f"| AUC {roc_auc_score(y_te, proba):.3f}")
        joblib.dump(pipe, model_dir / info["file"], compress=3)
        if key == meta["best_model"]:
            joblib.dump(pipe, model_dir / meta["final_model_files"]["joblib"], compress=3)
            with open(model_dir / meta["final_model_files"]["pickle"], "wb") as f:
                pickle.dump(pipe, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Models saved to", model_dir)


if __name__ == "__main__":
    main()
