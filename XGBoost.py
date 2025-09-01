from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pandas

from CleanRepro import process_data, prepare_train_test
from Downl import tickers


def model():
    # Use the first ticker only
    for ticker in tickers:

        # Process the data (feature engineering + cleaning)
        df = process_data(ticker)

        # Prepare train/test
        X_train_scaled, X_test_scaled, y_train, y_test = prepare_train_test(df, ticker)

        # Train Logistic Regression
        model = XGBClassifier(
            n_estimators=1000,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.95,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            eval_metric="logloss"
        )

        model.fit(X_train_scaled, y_train)

        # Make predictions
        y_pred = model.predict(X_test_scaled)

        # Evaluation
        print(f"\n=== Baseline Model Results for {ticker} ===")
        accuracy = (y_pred == y_test).mean()
        print(f"XGBoost Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    model()


    """   
    GradientBoostingClassifier / HistGradientBoostingClassifier
     / LightGBM

    """