from sklearn.ensemble import RandomForestClassifier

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
        model = RandomForestClassifier(
            n_estimators=200,       # number of trees for perf but slower 100-500
            max_depth=20,         # no limit, trees grow fully, risk overfit, 5-20 if overfit
            random_state=42,
            min_samples_leaf =20, #1-10 #if too small the noise will be captured, if too big it will give less attention to detail
            class_weight='balanced' # helps with 0/1 imbalance
        )

        model.fit(X_train_scaled, y_train)

        # Make predictions
        y_pred = model.predict(X_test_scaled)

        # Evaluation
        print(f"\n=== Baseline Model Results for {ticker} ===")
        print("Accuracy:", accuracy_score(y_test, y_pred))
        #print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
        #print("\nClassification Report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    model()


    """
    RandomForestClassifier
    GradientBoostingClassifier / HistGradientBoostingClassifier
    XGBoost / LightGBM

    """