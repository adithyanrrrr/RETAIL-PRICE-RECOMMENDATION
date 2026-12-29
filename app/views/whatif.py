import streamlit as st

import charts
from pricing.data import COMPETITORS
from ui import get_metrics, get_recommender

model = get_recommender()
st.title("What-if analysis")

if "last" not in st.session_state:
    st.info("Make a recommendation first; this page explores those inputs.")
    st.stop()

inputs, result = st.session_state["last"]
st.subheader("Price against competitor price")
spread = st.slider("Move all competitor prices by up to (%)", 5, 50, 30, step=5)
table = model.what_if(inputs, spread / 100)
st.pyplot(charts.what_if(table, sum(inputs[c] for c in COMPETITORS) / 3))
st.caption("Every point is a real model prediction. A flat line means competitor prices have "
           "little effect for this product; the previous price usually dominates.")
if not table.within_training_range.all():
    st.warning("Some points use competitor prices outside the training range.")
st.dataframe(table.round(2), hide_index=True)
st.download_button("Download this table (CSV)", table.to_csv(index=False),
                   "what_if.csv", "text/csv")

st.subheader("What the model relies on")
importance = get_metrics()["importance"]
st.pyplot(charts.horizontal_bars(importance.keys(), importance.values(),
                                 "Rise in MAE when the input is shuffled"))
st.caption("Permutation importance on validation data. It describes the model overall, "
           "not this single product, and does not prove cause and effect.")
