import streamlit as st

import charts
from pricing.data import CATEGORY, COMPETITORS
from pricing.recommender import InvalidInput
from pricing.validation import LABELS
from ui import get_data, get_recommender, get_store, money

FLOATS = ["comp_1", "comp_2", "comp_3", "lag_price", "freight_price", "product_score", "cost"]
WHOLE = {"weekend": range(0, 11), "holiday": range(0, 11), "month": range(1, 13)}

model = get_recommender()
data = get_data()
latest = data.sort_values("date").groupby("product_id").tail(1).set_index("product_id")


def fill_from(product_id: str) -> None:
    """Copy a product's latest dataset record into the form."""
    row = latest.loc[product_id]
    st.session_state["in_category"] = row[CATEGORY]
    for name in FLOATS[:-1]:
        st.session_state[f"in_{name}"] = float(row[name])
    for name in WHOLE:
        st.session_state[f"in_{name}"] = int(row[name])
    # The dataset has no cost column. This is only a starting value to edit.
    st.session_state["in_cost"] = round(float(row["unit_price"]) * 0.7, 2)


def on_example() -> None:
    fill_from(st.session_state["example"])


if "in_category" not in st.session_state:
    fill_from(sorted(latest.index)[0])

with st.sidebar:
    st.selectbox("Load an example product", sorted(latest.index), key="example",
                 on_change=on_example,
                 help="Fills the form from that product's latest record. Cost starts at 70% of "
                      "its price because the dataset has no cost: replace it with your own.")
    st.selectbox("Category", model.categories, key="in_category",
                 format_func=lambda c: c.replace("_", " ").title())
    for name in FLOATS:
        st.number_input(LABELS[name], key=f"in_{name}",
                        step=0.1 if name == "product_score" else 1.0, format="%.2f")
    for name, options in WHOLE.items():
        st.selectbox(LABELS[name], list(options), key=f"in_{name}")
    clicked = st.button("Recommend price", type="primary")

st.title("Price recommendation")
st.caption("Estimated from historical retail records and the values you enter. "
           "It is not a live market price and not a profit-maximising price.")

selected_product = st.session_state["example"]
inputs = {name: st.session_state[f"in_{name}"] for name in ["category", *FLOATS, *WHOLE]}
inputs["product_id"] = selected_product
inputs["lag_qty"] = float(latest.loc[selected_product, "qty"])

if clicked:
    try:
        with st.spinner("Calculating..."):
            result = model.recommend(inputs)
    except InvalidInput as error:
        st.session_state.pop("last", None)
        for message in error.result.errors:
            st.error(message)
    except Exception as error:
        st.session_state.pop("last", None)
        st.error(f"The recommendation failed: {error}")
    else:
        st.session_state["last"] = (inputs, result)
        try:
            number = get_store().save(inputs, result)
            st.toast(f"Saved to history as #{number}")
        except Exception as error:
            st.warning(f"The result is shown but could not be saved: {error}")

if "last" not in st.session_state:
    st.info("Enter the product details in the sidebar, then press **Recommend price**.")
    st.stop()

used, result = st.session_state["last"]
if used != inputs:
    st.warning("The inputs have changed. The result below is for the earlier values.")
for message in result["warnings"]:
    st.warning(f"Unreliable: {message}")

first = st.columns(3)
first[0].metric("Recommended price", money(result["recommended_price"]), border=True)
first[1].metric("Price range",
                f"{money(result['range_low'])} to {money(result['range_high'])}", border=True)
first[2].metric("Confidence", result["confidence_level"], border=True)

second = st.columns(3)
second[0].metric("Strategy", result["strategy"], border=True)
second[1].metric("Margin", f"{result['margin']:.1%}", border=True)
second[2].metric("Decision", result["decision"], border=True)

show = {"Approve": st.success, "Review": st.warning, "Recheck": st.error}[result["decision"]]
reasons = [f"confidence is {result['confidence_level']}", f"margin is {result['margin']:.1%}"]
if result["warnings"]:
    reasons.append("an input is outside the training range")
show(f"**{result['decision']}** because " + ", ".join(reasons) + ".")

st.pyplot(charts.range_bar(result["range_low"], result["recommended_price"],
                           result["range_high"], sum(used[c] for c in COMPETITORS) / 3))

st.subheader("Demand and profit estimate")
st.warning("Demand and profit are experimental estimates. The improved model uses the selected "
           "example product's previous observed sales; the dataset is small, so verify estimates "
           "against actual sales before making business decisions.")
third = st.columns(2)
third[0].metric("Estimated quantity", f"{result['predicted_qty']:.0f} units", border=True)
third[1].metric("Estimated profit", money(result["profit"]), border=True)
