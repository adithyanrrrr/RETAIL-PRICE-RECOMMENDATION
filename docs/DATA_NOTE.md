# Data note

| Item | Value |
|---|---|
| Name | Retail Price Optimization |
| Source | https://www.kaggle.com/datasets/suddharshan/retail-price-optimization (as cited in the synopsis) |
| Uploader | suddharshan |
| File | data/raw/retail_price.csv |
| Size | 676 rows, 30 columns, 52 products, 9 categories |
| Period | January 2017 to August 2018, one row per product per month |
| Licence | **TO FILL from the Kaggle page (not verified)** |
| Collection method | **TO FILL from the Kaggle page (not verified)** |
| Synthetic content | **TO FILL: not established from the file** |
| Currency | Not stated in the file |

## Quality checks

- No missing values and no duplicate rows.
- 42 high quantity values by the 1.5 x IQR rule. Kept: they may be real sales.
- Each competitor column equals the product's own price in about 36% (comp_1), 47% (comp_2)
  and 43% (comp_3) of rows, probably because the product is itself the market reference.
  This is an inference. It can leak the target. Removing all three raised validation MAE
  from 3.67 to 4.48.
- `lag_price` matches the product's previous row in about 95% of comparisons. Used as given.
- About 47% of rows have a price equal to `lag_price`.
- `total_price` differs from qty x unit_price in 75 rows.
- `weekend` is a count of days (8-10), not a flag; weekend + weekday equals the days in a
  month. `holiday` (0-4) appears to be a count too.

## Columns used

| Column | Meaning (from names and values) | Treatment |
|---|---|---|
| unit_price | Average unit price in the month | Target |
| comp_1, comp_2, comp_3 | Competitor prices | Numeric |
| lag_price | Previous period's price | Numeric |
| freight_price | Average freight | Numeric |
| product_score | Rating out of 5 | Numeric |
| weekend, holiday, month | Calendar | Numeric |
| product_category_name | Category | One-hot |
| qty | Units sold | Target of the demand model only |
| product_id, month_year | Keys | Examples and time order only |

Excluded: `total_price` (contains the target); `customers`, `volume`, `s`, `ps1-3`,
`fp1-3`, product text/photo/weight measures, `weekday`, `year` (not in the synopsis input
list; some are only known after the month ends).

## Processing

1. Read the CSV; the file is never written.
2. Parse `month_year` as day-month-year; tidy category names.
3. Drop duplicates, missing or non-positive essential values (none in this file).
4. Sort by date and product.
5. One-hot encode category. No scaling: tree models do not need it, and ordinary linear
   regression predictions are unaffected by it.
6. Split by month boundaries: train 369 rows (Jan 2017-Jan 2018), validation 147
   (Feb-Apr 2018), test 160 (May-Aug 2018). This is about 55/22/24 rather than exactly
   60/20/20, so that no month is shared between sets.

Training and prediction both use `build_features`, so preprocessing is identical.
The old project's 50-row hand-made file is not used or combined.
