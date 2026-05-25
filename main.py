import os
import pandas as pd

from src.cleaning import load_data, prepare, add_floor_ratio, remove_outliers, filter_geo_outliers
from src.features import build_features
from src.model import compare_linear_models, train_random_forest, save_model

TRAIN_PATH = 'data/binaaz_train.csv'
TEST_PATH = 'data/binaaz_test.csv'
WIKI_PATH = 'data/baku_coordinates.xlsx'
TRIPSOME_PATH = 'data/tripsome_bina.csv'
MODEL_PATH = 'models/house_price_model.pkl'
COLUMNS_PATH = 'models/columns.json'


def main():
    os.makedirs('models', exist_ok=True)

    train_raw, test_raw = load_data(TRAIN_PATH, TEST_PATH)

    train_df = prepare(train_raw)
    test_df = prepare(test_raw)

    train_df = add_floor_ratio(train_df)
    test_df = add_floor_ratio(test_df)

    train_df = remove_outliers(train_df)
    train_df = filter_geo_outliers(train_df)
    test_df = filter_geo_outliers(test_df)

    train_df, test_df = build_features(train_df, test_df, WIKI_PATH, TRIPSOME_PATH)

    X = train_df.drop('Price_AZN', axis=1)
    y = train_df['Price_AZN']

    print("Linear model comparison:")
    print(compare_linear_models(X, y).to_string(index=False))

    print("\nTraining Random Forest (this may take a few minutes)...")
    model, best_params, best_score = train_random_forest(X, y)
    print(f"Best params: {best_params}")
    print(f"CV score:    {best_score:.4f}")

    save_model(model, X.columns, MODEL_PATH, COLUMNS_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    test_features = test_df.drop('Price_AZN', axis=1, errors='ignore')
    predictions = model.predict(test_features)

    results = pd.DataFrame({'Price_AZN_Predicted': predictions})
    results.to_csv('models/test_predictions.csv', index=False)
    print(f"Predictions saved to models/test_predictions.csv ({len(predictions)} rows)")


if __name__ == '__main__':
    main()
