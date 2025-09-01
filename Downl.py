import yfinance as yf
import pandas as pd
import os

# List of tickers 
tickers = [ 
    "SPY"
     ]

data_path = os.path.join(os.path.dirname(__file__), "data")


def download_and_save():
    data = yf.download(tickers, start="2005-01-01", auto_adjust=True)#, end="2025-01-01")
    os.makedirs(data_path, exist_ok=True)

    for ticker in tickers:
        df = data.xs(ticker, axis=1, level=1)
        #df = data["Close"][ticker].to_frame()
        file_path = os.path.join(data_path, f"{ticker}_data.csv")
        df.to_csv(file_path)
        print(f"Saved {file_path}")

    print(data.head())

if __name__ == "__main__": download_and_save()


'''

# US ETFs
tickers = [
    "SPY", "QQQ", "IWM"
]

# US large-cap stocks
tickers = [
    "AAPL",  # Apple
    "MSFT",  # Microsoft
    "AMZN",  # Amazon
    "GOOGL", # Alphabet
    "NVDA"   # Nvidia
]

# International ETFs
tickers = [
    "VGK",  # Europe
    "EWJ",  # Japan
    "MCHI", # China
    "FXI"   # China large-cap
]

# EU large-cap stocks
tickers = [
    "ASML.AS",  # ASML (Netherlands)
    "SAP.DE",   # SAP (Germany)
    "NESN.SW",  # Nestlé (Switzerland)
    "AIR.PA",   # Airbus (France)
    "RDSA.AS"   # Shell (Netherlands)
]

# Cryptocurrencies
tickers = [
    "BTC-USD",
    "ETH-USD",
    "PAXG-USD",
    "WBTC-USD"
]


tickers = [
    "SPY", "QQQ", "VGK", "MCHI", "EWJ", "IWM", "FXI",  # ETFs
    "BTC-USD", "ETH-USD", "PAXG-USD", "WBTC-USD"       # Cryptos
    ]




| Symbol  | Name                          | Tracks                   | Why it matters          |
| ------- | ----------------------------- | ------------------------ | ----------------------- |
| **SPY** | SPDR S\&P 500 ETF             | 500 largest US companies | Benchmark of US economy |
| **QQQ** | Invesco QQQ ETF               | Nasdaq-100 (tech heavy)  | Big tech exposure       |
| **DIA** | SPDR Dow Jones Industrial ETF | Dow Jones 30 stocks      | Blue-chip index         |
| **IWM** | iShares Russell 2000 ETF      | Small-cap US companies   | Risky, high growth      |
| **EFA** | iShares MSCI EAFE ETF         | Europe, Asia, Australia  | Global exposure         | EFA = Developed-world stocks outside the U.S.
| **EWJ** | iShares MSCI Japan ETF        | Japanese market          | International exposure  |

| **VGK**  | Vanguard FTSE Europe ETF    | Large/mid European companies                 | Europe |
| **RSX**  | VanEck Russia ETF           | Russian stocks (⚠️ suspended since 2022 war) | Russia |
| **FXI**  | iShares China Large-Cap ETF | 50 largest Chinese companies                 | China  |
| **MCHI** | iShares MSCI China ETF      | Broader Chinese market                       | China  |

'''


# Save to CSV

"""
Use something else than just the closing price
"""