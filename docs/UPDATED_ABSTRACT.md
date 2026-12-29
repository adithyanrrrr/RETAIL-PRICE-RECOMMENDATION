# Revised abstract (draft for guide approval)

Pricing affects a retailer's sales, profit and competitiveness, yet small sellers often
set prices by experience or by copying competitors. This project is a retail price
recommendation system built on the public Kaggle Retail Price Optimization dataset of 676
monthly product records. Linear Regression, Random Forest and Gradient Boosting models
predict unit price from competitor prices, previous price, category, product score,
freight and calendar values, using a time-ordered split. A Streamlit application checks
inputs and reports a price, range, confidence level, strategy label, margin and decision
by stated rules, and stores each recommendation in SQLite.

The selected Random Forest achieved R2 0.984 and MAPE 4.98% on the test period. It did not
improve on simply reusing the previous price (MAE 5.04 against 3.36), and it was sensitive
to small changes in that input. The quantity model used for profit estimates was
unreliable. The study shows the importance of comparing a model with simple baselines
before trusting a high R2. The system gives decision support from historical data; it is
not real-time or profit-maximising pricing.
