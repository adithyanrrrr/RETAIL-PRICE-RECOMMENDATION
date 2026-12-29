import streamlit as st

import charts
from pricing.data import CATEGORY
from ui import get_data

data = get_data()
st.title("Data explorer")

chosen = st.multiselect("Categories", sorted(data[CATEGORY].unique()))
view = data[data[CATEGORY].isin(chosen)] if chosen else data

top = st.columns(3)
top[0].metric("Rows", len(view), border=True)
top[1].metric("Products", view.product_id.nunique(), border=True)
top[2].metric("Median unit price", f"{view.unit_price.median():,.2f}", border=True)

monthly = view.groupby("date").agg(price=("unit_price", "mean"), qty=("qty", "sum"))
left, right = st.columns(2)
with left:
    st.subheader("Average price by month")
    st.pyplot(charts.line(monthly.index, monthly.price, "Month", "Average unit price"))
    st.subheader("Price distribution")
    st.pyplot(charts.histogram(view.unit_price, "Unit price"))
with right:
    st.subheader("Units sold by month")
    st.pyplot(charts.line(monthly.index, monthly.qty, "Month", "Units"))
    st.subheader("Average price by category")
    by_category = view.groupby(CATEGORY).unit_price.mean().sort_values(ascending=False)
    st.pyplot(charts.horizontal_bars(by_category.index, by_category.values, "Unit price"))

st.caption("The set of products differs between months, so monthly averages are not a price index.")
st.subheader("Records")
st.dataframe(view.drop(columns="date"), hide_index=True)
