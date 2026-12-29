# Retail Price Recommendation System

Machine Learning Based Retail Price Recommendation System using the Kaggle
Retail Price Optimization dataset. BCA Semester VI, Adithyan R (12412777).

It recommends a unit price from historical records and user-entered values. It is
**not** real-time dynamic pricing and does not claim to maximise profit.

## Install and run

Needs Python 3.11 or later. Developed and tested on Python 3.13 only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/train.py            # builds the model, metrics and report
pytest                             # 42 tests
streamlit run app/streamlit_app.py
```

Run `train.py` before the first start: a saved model only loads with the same
scikit-learn version that trained it. Optional settings: copy `.env.example` to `.env`.
`python scripts/train.py --skip-test` tunes without scoring the test set.

## Features

| Screen | What it does |
|---|---|
| Recommend | Input checks, price, range, confidence, strategy, margin, decision, demand and profit estimate; example products fill the form |
| What-if analysis | Real predictions as competitor prices move; permutation importance; CSV |
| History | SQLite records, filter by decision, CSV export, delete |
| Data explorer | Trends, distribution and category comparison |
| Model report | Baselines, test results, targets met or missed, leakage checks |

## Rules

| Output | Rule |
|---|---|
| Price range | Price ± half of the 10th-90th percentile spread of the Random Forest trees, so range width equals the spread |
| Confidence | Width / price: under 10% High, 10-20% Medium, over 20% Low |
| Strategy | Gap to average competitor: over +5% Premium, under -5% Competitive, else Balanced |
| Margin, profit | (price - cost) / price; (price - cost) x predicted quantity |
| Decision | Recheck if Low, negative margin or out-of-range input; else Approve if High and margin at least 10%; else Review |

Zero or negative prices, scores and costs are rejected. Freight may be 0 because the
dataset contains free shipping. The thresholds are the synopsis's initial values; they were
not changed. On validation, error rose from High to Medium to Low confidence.

## Headline results (test: May-Aug 2018, 160 rows)

| | MAE | MAPE | R2 |
|---|---|---|---|
| Random Forest | 5.04 | 4.98% | 0.984 |
| Baseline: previous price | **3.36** | **3.13%** | 0.985 |
| Baseline: average competitor | 37.26 | 32.84% | -0.076 |

**The model does not beat the previous-price baseline.** Targets for R2, MAE and MAPE
are met; the 15% improvement and 5% noise targets are not. See `docs/TESTING_REPORT.md`.

## Structure

```
app/            Streamlit entry point, screens, charts (no ML logic)
src/pricing/    config, data, validation, rules, training, recommender, database, report
scripts/        train.py
tests/          pytest suite
db/             schema.sql (the .db file is created on first use)
data/raw/       original dataset, unchanged (checksum in data/SHA256SUMS)
models/         model.joblib, metrics.json
reports/        evaluation_report.md (generated)
docs/           data note, architecture, comparison, testing, revised abstract
```

## Security

Database values are passed as query parameters. No personal data is stored. A `joblib`
file can run code when loaded, so only load a model you trained yourself.

## Limitations and future work

- Previous price dominates the model; without it validation R2 falls from 0.987 to 0.621.
- The demand model was improved with product identity and previous observed quantity. On the
  time-ordered validation split it achieved MAE 8.26 units and R2 0.403, compared with a
  median baseline MAE of 10.29. On the later test split it achieved MAE 9.36 and R2 0.169;
  demand and profit estimates remain experimental, not business-grade forecasts.
- 676 rows, 52 products, one source. Results do not carry over to other markets.
- No user accounts or live data (outside the agreed scope).
- Future work: predict the price *change*, forecast demand with more history, use live
  competitor data. Any new method needs fresh, later data for a fair test, because the
  present test set has now been seen.

## Acknowledgement

Dataset: suddharshan, "Retail Price Optimization", Kaggle. Libraries: see
`requirements.txt`. Code and documentation were drafted with AI assistance (Claude,
Anthropic). Review it, and declare this as your college requires.
