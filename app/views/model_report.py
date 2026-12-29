import pandas as pd
import streamlit as st

import charts
from ui import get_metrics

m = get_metrics()
st.title("Model report")
st.caption(f"Selected on validation data: {m['best_model']}. Trained {m['trained_at']} UTC.")


def table(scores):
    st.dataframe(pd.DataFrame(scores).T.round(3))


st.subheader("Data split (by time)")
st.dataframe(pd.DataFrame(m["split"]).T)
st.subheader("Validation results")
table(m["validation"])

test = m["test"]
if test:
    st.subheader("Test results (most recent records)")
    table(test["scores"])
    st.subheader("Targets from the synopsis")
    missed = [t for t in test["targets"] if not t["met"]]
    if missed:
        st.warning(f"{len(missed)} of {len(test['targets'])} targets are not met.")
    st.dataframe(pd.DataFrame(test["targets"]), hide_index=True)
    st.pyplot(charts.actual_vs_predicted(
        [p["actual"] for p in test["predictions"]],
        [p["predicted"] for p in test["predictions"]]))
    st.subheader("Changed and unchanged prices")
    table(test["subsets"])
    st.subheader("Error by category")
    table(test["by_category"])

st.subheader("Leakage checks (validation)")
table(m["ablation_validation"])
st.subheader("Confidence levels against actual error (validation)")
table(m["confidence_check_validation"])
d = m["demand_model"]
st.subheader("Demand model")
if d["validation"]["mae"] < d["validation_median_baseline"]["mae"]:
    st.success(f"Demand model: validation R2 {d['validation']['r2']:.3f}; MAE "
               f"{d['validation']['mae']:.2f} units versus "
               f"{d['validation_median_baseline']['mae']:.2f} for the median baseline.")
else:
    st.warning(f"Demand model remains weak: validation R2 {d['validation']['r2']:.3f}; MAE "
               f"{d['validation']['mae']:.2f} units versus "
               f"{d['validation_median_baseline']['mae']:.2f} for the median baseline.")
st.caption(d.get("model", "Demand model"))
