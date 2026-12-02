# Soccer Player Rating Analysis | Regression in Python

I built a Python regression workflow to estimate published FIFA ratings from recorded player attributes. I evaluated the model on 18,207 player records using a shared holdout for both models. **Ridge regression reduced mean absolute error from 5.35 to 1.80 rating points** compared with predicting the training-set average.

[Verification script](analysis/verify.py) · [Source data](football.csv) · [Original report](football.docx)

## What I built

The original project explored player attributes, cleaned measurements, grouped positions, and experimented with linear regression. The updated Python analysis uses pandas and scikit-learn to compare a baseline and ridge regression. It uses age, position, and selected skills such as reactions, passing, tackling, and goalkeeping.

## What I found

### Published ratings centered around 66

The median overall rating was **66**, and ratings ranged from **46 to 94**.

![Distribution of published player ratings](charts/rating-distribution.svg)

### The model reduced average error by about 66%

| Model | Mean absolute error | Holdout R² |
| --- | ---: | ---: |
| Training-set average | 5.35 points | Approximately 0 |
| Ridge regression | **1.80 points** | **0.886** |

![Mean absolute error for both models on the same holdout](charts/holdout-error.svg)

### The prediction plot shows where the model agrees with the published rating

The dashed line marks an exact match. The shaded bins show where held-out players cluster and where individual predictions depart from the published ratings.

![Predicted versus published overall ratings on held-out players](charts/actual-vs-predicted.svg)

## How I verified it

- Checked for duplicate player IDs and held out **5,463 players** using a seeded 70/30 split. Both models used the same holdout.
- Fit missing-value imputation, scaling, and position encoding on training rows only. Excluded Potential, derived position ratings, market value, and wages.
- Reviewed the [original script](Fifa_cleaning.py). It uses a machine-specific path, drops an already removed column, and scales before splitting. The metrics above come from the rerunnable verification script. R² describes model fit for a numeric outcome.

Run from the repository root with Python 3.11 or later:

```bash
python -m pip install pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8
python analysis/verify.py
```

## What action it supports

Use the model to explore how closely a set of published skill attributes approximates the game rating and to identify large errors for review. The split tests players from the same snapshot. A scouting decision would require independent match performance data and validation on later seasons.

[Original report](football.docx) · [Original cleaned dataset](FootBall_cleaned.csv)
