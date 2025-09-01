from lightgbm import LGBMClassifier
from CleanRepro import process_data, prepare_train_test
from Downl import tickers

import warnings

def model():
    warnings.filterwarnings("ignore")
    # Use the first ticker only
    for ticker in tickers:

        # Process the data (feature engineering + cleaning)
        df = process_data(ticker)

        # Prepare train/test
        X_train_scaled, X_test_scaled, y_train, y_test = prepare_train_test(df, ticker)
        max_depthX=12
        # Train LGBM with manually chosen hyperparameters
        model = LGBMClassifier(
            n_estimators=1700, #100-3000
            learning_rate=0.05,
            max_depth=max_depthX,
            num_leaves=pow(2,max_depthX),
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            reg_alpha=0.2,       # L1 penalty: sparsity
            reg_lambda=0.1,      # L2 penalty: smooths weights
            min_child_samples=30, # minimum samples per leaf
            verbose=-1             #no more warning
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


    """   
    GradientBoostingClassifier / HistGradientBoostingClassifier
     / LightGBM

    """