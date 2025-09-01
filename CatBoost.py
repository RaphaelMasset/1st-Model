from catboost import CatBoostClassifier
from CleanRepro import process_data, prepare_train_test
from Downl import tickers

def model():
    
    # Use the first ticker only
    for ticker in tickers:

        # Process the data (feature engineering + cleaning)
        df = process_data(ticker)

        # Prepare train/test
        X_train_scaled, X_test_scaled, y_train, y_test = prepare_train_test(df, ticker)
     
        # CatBoost Classifier
        model = CatBoostClassifier(
            iterations=1100,      # boosting rounds
            learning_rate=0.097,   # step size
            depth=4,              # tree depth
            l2_leaf_reg=3,        # L2 regularization
            random_seed=42,
            verbose=0             # suppress logs
        )

        # Fit model
        model.fit(X_train_scaled, y_train)

        # Make predictions
        y_pred = model.predict(X_test_scaled)

        # Evaluation
        accuracy = (y_pred == y_test).mean()
        print(f"\n=== Baseline Model Results for {ticker} ===")
        print(f"LightGBM Accuracy: {accuracy:.4f}")

 
     
if __name__ == "__main__":
    model()


#dynamic model weighting across time regimes for the same asset.
#Dynamic stacking with time-aware weighting
#Train a meta-model (Logistic Regression, XGBoost, etc.) not just on model predictions, but also on market state features (volatility, ATR, SMA slope, RSI, etc.).