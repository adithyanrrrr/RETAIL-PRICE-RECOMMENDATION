# Testing and verification report

Environment: Linux, Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3.

## Done

- `pytest`: 42 passed. Covers rule boundaries, input rejection and flagging, data split,
  feature consistency, dataset checksum, saved-model reproduction, what-if consistency,
  history after reopening, delete, and parameterised storage.
- `scripts/train.py` ran end to end on the real dataset.
- Each screen's Python was executed against a stand-in for the Streamlit library,
  including a recommendation and an invalid input.
- Three charts (range, what-if, importance) were rendered to images and inspected.

## NOT done (Streamlit was not available; installs were disabled)

- The real app has never been started. Layout, navigation, widget behaviour, state across
  pages, downloads and appearance are **untested**.
- The pinned `streamlit==1.67.0` has not been installed or run with this code.
- `pip install -r requirements.txt` has not been run on a clean machine.
- Python 3.11 and 3.12, Windows, Chrome, Edge and mobile layouts are untested.
- The 2-second response requirement has not been timed in the app.

## Checklist for you

- [ ] Install, train, run `pytest`, start the app
- [ ] Load an example and get a recommendation within 2 seconds
- [ ] Change an input: the old result stays, with a notice
- [ ] Enter 0 as a competitor price: an error appears
- [ ] Enter a very large previous price: flagged, decision Recheck
- [ ] Visit another page and return: inputs are kept
- [ ] Restart the app: history is still there; download the CSV
- [ ] Open all five screens in Chrome and Edge

## Targets (test set, scored in one final run)

| Target | Result | Met |
|---|---|---|
| R2 at least 0.80 | 0.984 | Yes |
| MAE within 10% of mean price | 5.19% | Yes |
| MAPE at most 10% | 4.98% | Yes |
| MAE 15% below best baseline | 50% **worse** than previous price | No |
| 5% noise moves price at most 10% | worst 63.5% (previous price) | No |

R2 is above 0.98, which the synopsis says to check for leakage. The previous-price baseline
alone scores 0.985, so the high value mainly reflects stable prices. `total_price` is
excluded; competitor columns remain a possible leak (see the data note).

## Why the two targets fail

- **Baseline.** In the test period 78 of 160 prices did not change; copying the previous
  price is exact for those. Where prices did change, it still did slightly better (MAE 6.55
  against 7.23). On validation the forest was ahead by only 6% (3.67 against 3.91), and
  that lead did not hold on later data.
- Likely contributor (not proven): tree models predict from groups of training prices and
  follow an individual product's price less closely than copying it.
- **Noise.** A forest changes in steps. A small change in previous price can move a row
  into a very different group. Over 10% change occurred in 9.4% of previous-price cases.

The model was not altered after seeing these results.
