from sklearn.ensemble import HistGradientBoostingClassifier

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
        model = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=5,
            max_iter=750,
            min_samples_leaf=20,
            random_state=42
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