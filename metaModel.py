import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
from CleanRepro import process_data, prepare_train_test
from Downl import tickers

def collect_predictions(n_splits=5):
    all_oof_results = []  # For meta-model training
    all_results = []      # For test predictions per ticker

    for ticker in tickers:
        df = process_data(ticker)
        X_train, X_test, y_train, y_test = prepare_train_test(df, ticker)

        # Define base models
        models = {
            "catboost": CatBoostClassifier(iterations=1100, learning_rate=0.097, depth=4,
                                           l2_leaf_reg=3, random_seed=42, verbose=0),
            "lgbm": LGBMClassifier(n_estimators=1700, learning_rate=0.05, max_depth=12,
                                   num_leaves=4096, subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, reg_alpha=0.2, reg_lambda=0.1,
                                   min_child_samples=30, verbose=-1),
            "rf": RandomForestClassifier(n_estimators=200, max_depth=20,
                                         random_state=42, min_samples_leaf=20,
                                         class_weight='balanced'),
            "xgb": XGBClassifier(n_estimators=1000, max_depth=2, learning_rate=0.04,
                                 subsample=0.95, colsample_bytree=0.8, min_child_weight=5,
                                 gamma=0.1, reg_alpha=0.1, reg_lambda=1, random_state=42,
                                 eval_metric="logloss")
        }

        # --- TimeSeriesSplit for OOF predictions ---
        #no shuffle for finacial data or they loose their meaning
        tscv = TimeSeriesSplit(n_splits=n_splits)
        #initialize at 0
        oof_preds = {name: np.zeros(len(y_train)) for name in models}

        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

            for name, model in models.items():
                model.fit(X_tr, y_tr)
                oof_preds[name][val_idx] = model.predict_proba(X_val)[:, 1]  # prob of "up"

        # --- Build DataFrame for meta-model training (OOF) ---
        oof_df = pd.DataFrame({
            'pred_catboost': oof_preds['catboost'],
            'pred_lgbm': oof_preds['lgbm'],
            'pred_rf': oof_preds['rf'],
            'pred_xgb': oof_preds['xgb'],
            'y_true': y_train.values,
            'date': df.index[:len(y_train)]  # keep original indices if needed
        })
        all_oof_results.append(oof_df)

        # --- Fit base models on full training set and predict on test set ---
        preds = pd.DataFrame({'y_true': y_test.values})
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds[f'pred_{name}'] = model.predict_proba(X_test)[:, 1]

        preds['date'] = pd.Series(y_test).index
        all_results.append(preds)

    # --- Combine results from all tickers ---
    final_results = pd.concat(all_results, ignore_index=True)
    final_results = final_results.dropna(subset=['y_true', 'pred_catboost', 'pred_lgbm', 'pred_rf', 'pred_xgb'])

    # --- Combine OOF results for meta-model training ---
    meta_train = pd.concat(all_oof_results, ignore_index=True)
    X_meta_train = meta_train[['pred_catboost', 'pred_lgbm', 'pred_rf', 'pred_xgb']]
    y_meta_train = meta_train['y_true']

    # --- Train meta-model (learn to weight predictions) ---
    meta_model = LogisticRegression()
    meta_model.fit(X_meta_train, y_meta_train)

    # --- Evaluate on test set ---
    X_meta_test = final_results[['pred_catboost', 'pred_lgbm', 'pred_rf', 'pred_xgb']]
    y_meta_test = final_results['y_true']
    y_pred_meta = meta_model.predict(X_meta_test)
    acc = accuracy_score(y_meta_test, y_pred_meta)
    print(f"Meta-model accuracy on test sets: {acc:.4f}")

    return final_results, meta_model

if __name__ == "__main__":
    results, meta_model = collect_predictions()
    print(results.head())
