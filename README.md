# Baku House Price Prediction

Predicts apartment prices in Baku using listings scraped from bina.az. Covers the full pipeline from raw data to a tuned Random Forest model (~0.77 R²).

## What it does

- Cleans and translates raw listing data (Azerbaijani → English, mixed-format fields)
- Engineers features: floor ratio, scaled area, location clusters based on haversine distance from Baku city centre landmarks
- Compares linear models (Linear Regression, Lasso, Ridge) via GridSearchCV
- Tunes a Random Forest with RandomizedSearchCV
- Outputs predictions on the held-out test set

## Stack

Python · pandas · scikit-learn · geopy

## Data

The dataset (`binaaz_train.csv`, `binaaz_test.csv`) and landmark files (`baku_coordinates.xlsx`, `tripsome_bina.csv`) are not included in the repo. Place them in `data/` before running.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

Model and predictions are saved to `models/`.
