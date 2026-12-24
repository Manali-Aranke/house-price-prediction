# Summary

- Data: 1,460 house sales in Ames, Iowa, with 75 columns used. 1,022 rows to learn from, 438 held back.
- The 2022 report gave accuracy as 85% (linear regression), 95% (gradient boosting) and 99% (XGBoost).
- On the 438 held-back houses the saved 2022 output shows R squared of 0.851, 0.890 and 0.876.
  The 99% is XGBoost's score on the rows it learned from (0.99997).
- Re-run here without scikit-learn: linear regression 0.8510 held back, gradient boosting 0.9379 on
  training rows and 0.8902 held back. Five folds on the training rows: 0.817 to 0.874, mean 0.852.
- In money terms on the held-back houses: guessing the median price misses by 25.4% for the typical house,
  linear regression by 8.0%, gradient boosting by 7.5%.
- With every step learned from the training rows only: linear 0.834, gradient boosting 0.872.
  With graded columns in their real order as well: linear 0.842, gradient boosting 0.875.
  Gradient boosting on all 75 columns: 0.897.
- Test file: the 2022 predictions have a median of $106,827, with 599 of 1,459 under $100,000.
  In the training file the median sale is $163,000 and 114 of 1,460 sold under $100,000.
  Prepared the 2022 way the re-run gives a median of $119,055. Prepared like the training rows: $157,208.
- The 438 held-back houses, prepared the 2022 test-file way: gradient boosting R squared -0.40,
  typical miss 34%.
- Sale price goes most closely with the overall quality rating (correlation 0.79) and living area (0.71).
