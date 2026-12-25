# House prices: the 99% model scores 88% on houses it had not seen

In December 2022 I built a house price model as MSc coursework and reported its best accuracy as 99%. This repository re-runs that notebook step by step, scores every model on houses it never saw, and fixes an error that made every prediction for new houses too low.

**Tools:** Python, Jupyter Notebook, pandas, scikit-learn, XGBoost. **Portfolio:** [manaliaranke.vercel.app](https://manaliaranke.vercel.app)

## The 2022 original, in a Jupyter notebook

![Correlation heatmap from my notebook](original-2022/notebook-correlation-heatmap.png)

The notebook has 295 cells, 140 of them code. It uses pandas and numpy for the data, matplotlib, seaborn and plotly for the charts, and scikit-learn and xgboost for the models. The steps, in order:

1. Load the data and describe it.
2. Deal with the missing values.
3. Look at the sale price, the numerical features and how they correlate, then the categorical features.
4. Log transform the skewed features, encode the categories, scale everything between 0 and 1 and split into training and test sets.
5. Pick features with a lasso model.
6. Fit linear regression, gradient boosting and XGBoost.
7. Write the submission file.

Feature selection, cell 257:

```python
# Using SelectFromModel with lasso for selecting best features.
feature_sel_model = SelectFromModel(Lasso(alpha=0.005, random_state=0)) 
feature_sel_model.fit(X_train, y_train)
```

The XGBoost model, cell 283:

```python
xgb0 = XGBRegressor(n_estimators=1000, learning_rate=0.05, gamma=0, subsample=0.75,max_depth=7,random_state=5,
                   min_child_weight=1,colsample_bytree=0.8)
```

![Feature importances for the XGBoost model, from my notebook](original-2022/notebook-xgboost-feature-importance.png)

The notebook file is not in this repository, because its saved output shows rows of the competition data.

## The re-check

![Scores on seen and unseen houses, and price by quality rating](outputs/chart.png)

## The question

What will a house in Ames, Iowa sell for, given what is known about it, and which features matter most?

The data is 1,460 sales from 2006 to 2010 with 79 features each. The notebook used 75 of them. Each model learned from 1,022 sales and was tested on the other 438.

## What the 2022 report said

Accuracy of 85% for linear regression, 95% for gradient boosting and 99% for XGBoost. It chose XGBoost.

## What the re-check found

### 1. The 99% was measured on houses the model had already seen

| Model | 2022 report | Houses seen in training | 438 houses held back |
|---|---|---|---|
| Linear regression | 85% | 0.879 | 0.851 |
| Gradient boosting | 95% | 0.938 | 0.890 |
| XGBoost | 99% | 0.99997 | 0.876 |

The figures are R squared: the share of the variation in price that the model accounts for.

- XGBoost's 99% is its score on the rows it learned from. On the held-back houses it scores 0.876, behind gradient boosting.
- The 85% for linear regression was a held-back score. So the report compared one model's test result with another model's training result.
- I cannot trace the 95% to any saved output.

### 2. In money terms

| Method | Typical miss | Estimates within 10% of the sale price |
|---|---|---|
| Guess the median price every time | 25.4% | 19.4% |
| Linear regression | 8.0% | 61.0% |
| Gradient boosting | 7.5% | 63.7% |

Typical miss is the median gap between the estimate and the sale price, as a share of the sale price, on the 438 held-back houses.

### 3. Every prediction for new houses was too low

The notebook prepared the test file on its own. Four size columns were logged for the training rows and not for the test file, and the test file was scaled by its own smallest and largest values.

| Prices | Median | Under $100,000 |
|---|---|---|
| Sales in the training file | $163,000 | 114 of 1,460 |
| 2022 predictions for the test file | $106,827 | 599 of 1,459 |
| Re-run, test file prepared the 2022 way | $119,055 | 347 of 1,459 |
| Re-run, test file prepared like the training rows | $157,208 | 121 of 1,459 |

The test file has no sale prices, so I ran the same check where the answer is known. Prepared the 2022 test-file way, the 438 held-back houses score an R squared of -0.40 with gradient boosting, against 0.890 when prepared properly. That is worse than guessing the median. The typical miss goes from 7.5% to 34.1%.

### 4. Two smaller faults

- The scaling and the gap fills were learned from all 1,460 rows before the split, so the held-back houses were not fully unseen.
- Graded columns were coded by spelling. Kitchen quality of Excellent, Fair, Good and Typical became 0, 1, 2 and 3.

| Steps | Linear regression | Gradient boosting |
|---|---|---|
| As written in 2022 | 0.851 | 0.890 |
| Every step learned from the 1,022 training rows only | 0.834 | 0.872 |
| The same, with graded columns in their real order | 0.842 | 0.875 |
| Training rows only, boosting given all 75 columns | | 0.897 |

Across all of these the typical miss stays between 6.6% and 8.0%.

## What goes with price

- The overall quality rating has the closest link with sale price (correlation 0.79), ahead of living area (0.71).
- The boosting model takes 48% of its gain from the quality rating and 19% from living area.
- Median sale price by rating: $133,000 at 5, $160,000 at 6, $200,141 at 7 and $269,750 at 8. Three in four houses are rated 5, 6 or 7.

These are links in one set of sales. They do not show that raising the rating raises the price.

## What it means

- A score on the rows a model learned from shows how well it memorised them. The honest range for this work is an R squared of about 0.83 to 0.90, a typical miss of about 7% to 8% of the sale price.
- The straight-line model with 21 inputs is half a point behind the boosted model on typical miss, and each of its inputs can be explained to the person who has to use the estimate.
- No model score could show the test-file error, because every score was measured on rows that had been prepared correctly. Comparing the median prediction with the median sale price catches it in one line.

## How far to trust the figures

- 438 houses is a small test. On five folds of the training rows the boosting model ranges from 0.817 to 0.874. A gap of 0.01 or 0.02 between two rows of a table is inside that spread.
- R squared is measured on the log of price, as in the notebook. The money figures are on the price itself.
- XGBoost is not re-run, because the script uses the Python standard library only. Its two figures are the ones saved in the 2022 notebook.
- The re-run matches the saved output to 9 decimals for linear regression, and for gradient boosting on the training rows. On the held-back houses gradient boosting gives 0.8902 against 0.8898 saved: two equally good splits can be taken in a different order.
- One town, 2006 to 2010. Nothing here says how the model would do elsewhere.

## Run it

The data is not in this repository. `data/README.md` says where to get `train.csv` and `test.csv`. Put them in `data/`, then:

```
python analysis/house_prices.py
```

Python 3, standard library only. It takes about ten seconds and runs 14 tests. The first nine check the re-run against the figures the 2022 notebook printed.

## What is in the repository

| Path | What it is |
|---|---|
| `analysis/house_prices.py` | The 2022 steps, the three models written out in full, the checks and the tests |
| `data/README.md` | Where the data comes from and why it is not here |
| `data/predictions-2022.csv` | The 2022 predictions for the test file |
| `outputs/claims-and-scores.csv` | The report's figures against training and held-back scores |
| `outputs/held-back-scores.csv` | Every model and set of steps on the 438 held-back houses |
| `outputs/new-file-check.csv`, `outputs/held-back-as-a-new-file.csv` | The test-file error, shown two ways |
| `outputs/fold-check.csv` | Five-fold scores for the boosting model |
| `outputs/what-goes-with-price.csv`, `outputs/price-by-quality.csv` | Links with sale price |
| `outputs/summary.md`, `outputs/chart.html`, `outputs/chart.png` | The summary and the chart |

The 2022 notebook itself is not here, because its saved output shows rows of the data. The figures it printed are kept in the script, under `SAVED`.

## Source

Ames Housing data, compiled by Dean De Cock (Journal of Statistics Education, 2011), as issued for the Kaggle competition House Prices: Advanced Regression Techniques. MSc coursework, University of Exeter, December 2022, re-checked in 2026.
