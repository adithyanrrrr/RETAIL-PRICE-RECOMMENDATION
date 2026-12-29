import streamlit as st

from ui import get_store

store = get_store()
st.title("Recommendation history")
history = store.all()

if history.empty:
    st.info("No recommendations saved yet.")
    st.stop()

chosen = st.multiselect("Filter by decision", ["Approve", "Review", "Recheck"])
view = history[history.decision.isin(chosen)] if chosen else history
counts = st.columns(3)
for column, name in zip(counts, ["Approve", "Review", "Recheck"]):
    column.metric(name, int((history.decision == name).sum()), border=True)

st.dataframe(view, hide_index=True)
st.download_button("Download CSV", view.to_csv(index=False),
                   "recommendation_history.csv", "text/csv")

with st.expander("Delete records"):
    target = st.selectbox("Record number", history.recommendation_id)
    if st.button("Delete this record"):
        store.delete(target)
        st.rerun()
    sure = st.checkbox("I want to delete the whole history")
    if st.button("Delete everything", disabled=not sure):
        store.clear()
        st.rerun()
