import pandas
import numpy
import os
from sklearn.preprocessing import StandardScaler, RobustScaler
from Downl import tickers, data_path

# ===============================
# ---- Main Cleaning Function ----
# ===============================

def prepare_train_test(df, ticker, split_ratio=0.8):
    """
    Create target column, split data into train/test sets,
    and standardize the features.
    """
    #

    #train = df.iloc[:split_idx]
    #test = df.iloc[split_idx:]

    # Feature columns (exclude original price and target)
    #feature_cols = [col for col in df.columns if col not in [ticker, "Target"]]
    feature_cols = [col for col in df.columns 
                    if col not in ["Close", "Target", "High","Low","Open"]]

    X = df[feature_cols]
    y = df["Target"]

    split_idx = int(len(df) * split_ratio)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test

def process_data(ticker):
    file_path = os.path.join(data_path, f"{ticker}_data.csv")
    df = pandas.read_csv(file_path, index_col=0, parse_dates=True)
    df = df.dropna()
    
    # Apply transformations
    df = add_log_returns(df)
    df = add_lags(df)
    df = add_moving_averages(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_zscore(df)
    df = add_bollinger_bands(df)
    df = add_rolling_volatility(df)
    df = add_volume_features(df)
    df = add_price_range(df)


    # Target: 1 if next day's price > today, 0 if lower
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    
    df.dropna(inplace=True)  # drop last row (no next day)
    
   
    # --- Count 0/1 and proportions ---
    #total = len(df)
    #print(f"number of rows in {ticker} after processing: {total}")

    #count_0 = (df["Target"] == 0).sum()
    #count_1 = (df["Target"] == 1).sum()
    #print(f"Number of 0s (price down): {count_0}, proportion: {count_0/total:.2%}")
    #print(f"Number of 1s (price up):   {count_1}, proportion: {count_1/total:.2%}")

    return df 

def data_check():
    print(">>> Running Clean_reprocess_data.py")
    for ticker in tickers:
        df = process_data(ticker)
        print(f"\n--- {ticker} ---")
        print(df.head())
        print(df.info())
        print(f"Missing values:\n{df.isna().sum()}")


# ===============================
# ---- Feature Engineering ----
# ===============================

# calculate log return, for 100 and 110 ln(1.1) = 0.09531,
# with normal return we would have problems e.g. 100 * 150% then -150% would suggest an evolution of 0% but in truth the new value is 75..
def add_log_returns(df):
    df["Log_Returns"] = numpy.log(df["Close"] / df["Close"].shift(1))
    return df

#create two collumn (by default) in the dataframe with past valkue in it, shot memory for the model
def add_lags(df, col="Log_Returns", lags=[1, 2, 5, 10, 20]):
    for lag in lags:
        df[f"Lag{lag}"] = df[col].shift(lag)
    return df

#calc average in two collum by defaukt for last 10 and 50 days
def add_moving_averages(df, windows=[10, 50]):
    for w in windows:
        df[f"MA{w}"] = df["Close"].rolling(window=w).mean()  
    return df


#calc rsi for last 14 days
def add_rsi(df, window=14):
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    df[f"RSI{window}"] = 100 - (100 / (1 + rs))
    return df

#calc Exponentially Weighted Average for 12 and 26 days, make the average and substract it in MACD collumn
#Faster reaction to price changes → better for detecting trend than simple moving average
def add_macd(df, span1=12, span2=26, signal=9):
    #EMA12 responds faster to recent price changes
    ema1 = df["Close"].ewm(span=span1, adjust=False).mean()
    #EMA26 responds slower, giving the trend over a longer period.
    ema2 = df["Close"].ewm(span=span2, adjust=False).mean()
    #difference short-term trend to the long-term trend
    df["MACD"] = ema1 - ema2
    # 9-day(default) EMA of the MACD
    df["Signal_Line"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    return df

#z-score express how far a value is from the mean of a distribution in terms of standard deviations
def add_zscore(df, col="Log_Returns"):
    #from scikit-learn automatically computes z-scores for a dataset.
    scaler = StandardScaler()
    df[f"{col}_zscore"] = (df[col] - df[col].rolling(20).mean()) / df[col].rolling(20).std()

    return df

#Capture how far price is from its moving average, normalized by volatility. Often used for mean-reversion signals.
def add_bollinger_bands(df, window=20, num_std=2):
    rolling_mean = df["Close"].rolling(window).mean()
    rolling_std = df["Close"].rolling(window).std()
    df["BB_Upper"] = rolling_mean + (rolling_std * num_std)
    df["BB_Lower"] = rolling_mean - (rolling_std * num_std)
    df["BB_Width"] = df["BB_Upper"] - df["BB_Lower"]
    return df

#Measures market turbulence. High volatility often precedes reversals or trend continuation.
def add_rolling_volatility(df, col="Log_Returns", window=10):
    df[f"Volatility_{window}d"] = df[col].rolling(window).std()
    return df

#Volume spikes often signal important moves
def add_volume_features(df, vol_col="Volume", price_col="Log_Returns"):
    # On-Balance Volume: cumulative volume weighted by sign of return
    df["OBV"] = (numpy.sign(df[price_col]) * df[vol_col]).cumsum()
    # Volume z-score (detects unusual volume days)
    df["Volume_zscore"] = (df[vol_col] - df[vol_col].rolling(20).mean()) / df[vol_col].rolling(20).std()
    return df

#Measures intraday volatility/strength
def add_price_range(df):
    df["High_Low_Range"] = df["High"] - df["Low"]
    df["Close_Open_Change"] = df["Close"] - df["Open"]
    return df

#Add Rolling volatility spikes, ATR, volume momentum, cross-asset correlations (e.g., BTC vs ETH, BTC vs S&P500).

if __name__ == "__main__":
    data_check()



'''
Features are input variables for your model — pieces of information that help your model predict the target (e.g., price up/down tomorrow). Examples from your list:
Bollinger Bands → deviation of price from moving average ± k×std


Volume trends → moving average of volume, OBV


Lagged returns beyond 2 days → past returns at 3, 5, 10 days


Volatility features → rolling std of returns, ATR


Price Action / Candlestick features → high-low range, open-close differences, patterns


Cross-asset / macro features → correlations, index values, VIX


Dimensionality reduction features → PCA or factor analysis


Rolling correlations & lagged combinations → for multi-asset strategies


Purpose: These are just numbers you feed into your ML model. They are not “trades” by themselves.

Feature engineering

BTC may need features that better capture momentum, volatility, or cross-asset signals.

Try longer rolling windows, more cross-crypto correlations, or macro signals.

Hyperparameter tuning

For XGBoost / RF: grid search or randomized search for max_depth, learning_rate, n_estimators, subsample, colsample_bytree.

Avoid default parameters for volatile assets.

Alternative targets

Instead of next-day up/down, try next-3-day return direction or thresholded moves (only predict if move > 1%) to reduce noise.

Ensemble / stacking

Combine RF, XGBoost, maybe a simple LSTM on returns for BTC. Ensembles can reduce volatility in predictions.

Regularization

BTC model may benefit from heavier regularization (min_child_weight, gamma) to prevent overfitting to random spikes.


'''