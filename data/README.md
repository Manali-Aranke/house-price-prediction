# Data

The house sales data is not in this repository.

## What the script needs

Two files from the Kaggle competition House Prices: Advanced Regression Techniques:

| File | Rows | Columns |
|---|---|---|
| `train.csv` | 1,460 | 81, with the sale price |
| `test.csv` | 1,459 | 80, without it |

Get them from https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data. That needs a free Kaggle account and acceptance of the competition rules. Put both files in this folder, or pass another folder to the script:

```
python analysis/house_prices.py path/to/folder
```

## Why the data is not here

The competition rules limit the data to the competition and to academic, non-commercial use, and do not allow passing it on. So the files in `outputs/` hold scores, counts and medians only. None of them has a row for a single house.

## predictions-2022.csv

The prices my 2022 model predicted for the 1,459 houses of the test file: the house `Id` and the predicted `SalePrice`. They are model output, and they are wrong in the way the main README describes. The file is kept because the re-check starts from it.

## Source

Ames Housing data, compiled by Dean De Cock: "Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project", Journal of Statistics Education, volume 19, number 3, 2011.
