import json
import pickle
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ShuffleSplit
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor


def compare_linear_models(X, y):
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=1)
    algos = {
        'linear_regression': {'model': LinearRegression(), 'params': {}},
        'lasso': {'model': Lasso(), 'params': {'alpha': [0.5, 1, 2]}},
        'ridge': {'model': Ridge(solver='auto'), 'params': {'alpha': [0.5, 1, 2]}},
    }
    scores = []
    for name, config in algos.items():
        gs = GridSearchCV(config['model'], config['params'], cv=cv, return_train_score=False)
        gs.fit(X, y)
        scores.append({'model': name, 'best_score': gs.best_score_, 'best_params': gs.best_params_})
    return pd.DataFrame(scores)


def train_random_forest(X, y):
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=1)
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
    }
    rs = RandomizedSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        n_iter=20,
        cv=cv,
        random_state=1,
    )
    rs.fit(X, y)

    model = RandomForestRegressor(**rs.best_params_, random_state=42)
    model.fit(X, y)
    return model, rs.best_params_, rs.best_score_


def save_model(model, feature_columns, model_path, columns_path):
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(columns_path, 'w') as f:
        json.dump({'data_columns': list(feature_columns)}, f)
