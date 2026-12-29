# Old project and new project

| Area | Old | New |
|---|---|---|
| Data | 50 hand-made rows, no source | 676 records from a cited Kaggle dataset |
| Inputs | Demand, weather, competitor, stock, time | Category, 3 competitor prices, previous price, score, freight, calendar, cost |
| Evaluation | None | Time split, two baselines, MAE/RMSE/MAPE/R2, leakage and noise checks |
| Model | One untuned Random Forest | Three algorithms compared on validation |
| Feature importance | Hard-coded 55/25/10/6/4 | Computed by permutation |
| Confidence | Fixed points added by if-statements | Spread of the forest's trees |
| History | Lost with the session | SQLite, CSV export, delete |
| Validation | None | Rejects impossible values, flags unfamiliar ones |
| Structure | One script plus a trainer | Package, screens, scripts, tests |
| Saved model | pickle | joblib with version check |
| Tests | None | 42 pytest tests |

**Removed, with reasons**

- Weather, inventory and selling time: the new dataset has no such columns.
- "Market health" score and risk pie chart: invented formulas with no stated method.
- Decorative confidence, area and bar charts: they did not plot real information.

**Kept in improved form:** price recommendation, strategy label, confidence, profit
estimate, sensitivity chart, scenario table (what-if), explanation, decision, report
download (now CSV history and what-if export).
