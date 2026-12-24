"""Model performance page: compare all models, inspect one model at any threshold, feature importance."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # app/ folder, for "common"

from common import footer, get_csv, get_meta, model_label, setup_page

setup_page("Model Performance", "📈")
meta = get_meta()
preds = get_csv("test_predictions.csv")
y = preds["y_true"].values
names = {k: v["name"] for k, v in meta["models"].items()}

st.title("📈 Model Performance")
st.markdown(f"All numbers are measured on the **{meta['dataset']['test_rows']:,} test bookings** that were never used for "
            "training or tuning. Main metric: **F1 score of the cancelled class** (the classes are imbalanced: "
            f"{meta['dataset']['cancel_rate']:.1%} cancelled).")

# 1. Comparison table ---------------------------------------------------------------------------
rows = []
for k, v in meta["models"].items():
    rows.append({"Model": model_label(meta, k), "Search": v["search"], "CV F1": v["cv_f1"], "Threshold": v["threshold"],
                 **{m: v["test_metrics"][m] for m in ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"]},
                 "F1 before tuning": v["test_metrics_default"]["F1 score"]})
table = pd.DataFrame(rows).sort_values("CV F1", ascending=False)
st.subheader("All models (tuned, each at its own threshold)")
st.dataframe(table.style.format({c: "{:.3f}" for c in table.columns if c not in ("Model", "Search")})
             .highlight_max(subset=["CV F1", "Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"], color="#D4EDDA"),
             hide_index=True, width="stretch")

c1, c2 = st.columns(2)
SHORT = {"Logistic Regression": "Log. Reg.", "Decision Tree": "Dec. Tree", "Random Forest": "Rand. Forest",
         "Gradient Boosting (HistGB)": "HistGB", "XGBoost": "XGBoost"}
ba = pd.DataFrame([{"Model": SHORT.get(v["name"], v["name"]), "Stage": s, "F1": v[m]["F1 score"], "ROC-AUC": v[m]["ROC-AUC"]}
                   for v in meta["models"].values()
                   for s, m in [("Before tuning (0.5)", "test_metrics_default"), ("After tuning", "test_metrics")]])
for col, metric in [(c1, "F1"), (c2, "ROC-AUC")]:
    lo = 0.55 if metric == "F1" else 0.7
    col.altair_chart(alt.Chart(ba).mark_bar(clip=True).encode(
        x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=110)),
        xOffset=alt.XOffset("Stage:N", sort=["Before tuning (0.5)", "After tuning"]),
        y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[lo, 0.95 if metric == "ROC-AUC" else 0.76]), title=metric),
        color=alt.Color("Stage:N", sort=["Before tuning (0.5)", "After tuning"],
                        scale=alt.Scale(range=["#8C8C8C", "#4C72B0"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Model", "Stage", alt.Tooltip(f"{metric}:Q", format=".3f")]).properties(
        height=280, title=f"Test {metric} before vs after tuning"), width="stretch")

# 2. One model in detail ------------------------------------------------------------------------
st.subheader("Inspect one model")
c1, c2 = st.columns([1, 2])
keys = list(meta["models"])
key = c1.selectbox("Model", keys, index=keys.index(meta["best_model"]), format_func=lambda k: model_label(meta, k))
t = c2.slider("Decision threshold", 0.05, 0.95, float(meta["models"][key]["threshold"]), 0.01,
              help="Move it to see the trade-off between catching cancellations (recall) and false alarms (precision).")
p = preds[key].values
pred = (p >= t).astype(int)
m = st.columns(5)
m[0].metric("Accuracy", f"{accuracy_score(y, pred):.3f}")
m[1].metric("Precision", f"{precision_score(y, pred, zero_division=0):.3f}")
m[2].metric("Recall", f"{recall_score(y, pred):.3f}")
m[3].metric("F1 score", f"{f1_score(y, pred):.3f}")
m[4].metric("ROC-AUC", f"{roc_auc_score(y, p):.3f}", help="Does not depend on the threshold")

c1, c2 = st.columns([1, 1.4])
cm = confusion_matrix(y, pred)
cm_df = pd.DataFrame([{"Actual": a, "Predicted": b, "n": int(cm[i, j]), "share": cm[i, j] / cm[i].sum()}
                      for i, a in enumerate(["Kept", "Cancelled"]) for j, b in enumerate(["Kept", "Cancelled"])])
heat = alt.Chart(cm_df).encode(x=alt.X("Predicted:N", sort=["Kept", "Cancelled"]),
                               y=alt.Y("Actual:N", sort=["Kept", "Cancelled"]))
c1.altair_chart((heat.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None))
                 + heat.mark_text(fontSize=15).encode(text=alt.Text("n:Q", format=","),
                                                      color=alt.condition("datum.n > 6000", alt.value("white"),
                                                                          alt.value("black"))))
                .properties(height=260, title=f"Confusion matrix at threshold {t:.2f}"), width="stretch")
tn, fp, fn, tp = cm.ravel()
c1.caption(f"Caught {tp:,} of {tp + fn:,} cancellations; {fp:,} kept bookings flagged by mistake.")



@st.cache_data
def threshold_curve(key):
    """Precision, recall and F1 for thresholds 0.05..0.95, vectorised with NumPy (fast on small cloud CPUs)."""
    prob = preds[key].values[:, None]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    pr = prob >= grid
    tp = (pr & (y[:, None] == 1)).sum(0)
    prec = np.where(pr.sum(0) > 0, tp / np.maximum(pr.sum(0), 1), 0)
    rec = tp / (y == 1).sum()
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
    return pd.DataFrame({"threshold": grid, "Precision": prec, "Recall": rec, "F1 score": f1}).melt(
        "threshold", var_name="metric", value_name="score")


curve = threshold_curve(key)
lines = alt.Chart(curve).mark_line().encode(x=alt.X("threshold:Q", title="Threshold"),
                                            y=alt.Y("score:Q", title="Score"),
                                            color=alt.Color("metric:N", scale=alt.Scale(
                                                range=["#55A868", "#4C72B0", "#C44E52"]), title=None),
                                            tooltip=["metric", alt.Tooltip("threshold:Q"),
                                                     alt.Tooltip("score:Q", format=".3f")])
rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(strokeDash=[5, 4], color="black").encode(x="t:Q")
c2.altair_chart((lines + rule).properties(height=300, title="Precision, recall and F1 by threshold"),
                width="stretch")

# 3. ROC curves ---------------------------------------------------------------------------------
st.subheader("ROC curves of all tuned models")


@st.cache_data
def roc_table():
    rows = []
    for k in keys:
        fpr, tpr, _ = roc_curve(y, preds[k].values)
        idx = np.linspace(0, len(fpr) - 1, 300).astype(int)
        auc = meta["models"][k]["test_metrics"]["ROC-AUC"]
        rows.append(pd.DataFrame({"FPR": fpr[idx], "TPR": tpr[idx], "Model": f"{names[k]} (AUC {auc:.3f})"}))
    return rows


roc_rows = roc_table()
roc_df = pd.concat(roc_rows)
diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="grey").encode(x="x",
                                                                                                           y="y")
st.altair_chart((alt.Chart(roc_df).mark_line().encode(
    x=alt.X("FPR:Q", title="False positive rate"), y=alt.Y("TPR:Q", title="True positive rate (recall)"),
    color=alt.Color("Model:N", legend=alt.Legend(orient="bottom-right", title=None))) + diag).properties(height=380),
    width="stretch")

# 4. Feature importance and hyperparameters ----------------------------------------------------
best = meta["models"][meta["best_model"]]["name"]
st.subheader(f"Feature importance of the final model ({best})")
c1, c2 = st.columns(2)
perm = get_csv("feature_importance_permutation.csv", index_col=0).iloc[:15, 0].reset_index()
perm.columns = ["input", "importance"]
c1.altair_chart(alt.Chart(perm).mark_bar(color="#C44E52").encode(
    x=alt.X("importance:Q", title="Drop in F1 when the input is shuffled"), y=alt.Y("input:N", sort="-x", title=None),
    tooltip=["input", alt.Tooltip("importance:Q", format=".4f")]).properties(
    height=400, title="Permutation importance (inputs)"), width="stretch")
bi = get_csv("feature_importance_builtin.csv", index_col=0).iloc[:15, 0].reset_index()
bi.columns = ["column", "importance"]
c2.altair_chart(alt.Chart(bi).mark_bar(color="#4C72B0").encode(
    x=alt.X("importance:Q", title="Built-in importance"), y=alt.Y("column:N", sort="-x", title=None),
    tooltip=["column", alt.Tooltip("importance:Q", format=".4f")]).properties(
    height=400, title="Built-in importance (model columns)"), width="stretch")

st.subheader("Hyperparameter tuning")
hp = get_csv("best_hyperparameters.csv")
st.dataframe(hp, hide_index=True, width="stretch")
footer()
