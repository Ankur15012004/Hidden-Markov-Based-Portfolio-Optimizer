# src/features.py
import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler
import joblib

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def prepare_hmm_dataset():
    """
    Generates the dataset used to train the Hidden Markov Model (Market Regime).
    """
    print("--- Generating HMM Features ---")
    
    # 1. Load Macro Data
    macro_path = os.path.join(config.RAW_DATA_DIR, 'macro_data.csv')
    if not os.path.exists(macro_path):
        print(f"❌ Error: {macro_path} not found. Run data_loader first.")
        return

    df = pd.read_csv(macro_path, index_col=0, parse_dates=True)
    
    # 2. Calculate Features (Returns & Volatility)
    # Nifty50 Returns
    df['Nifty50_Ret'] = df['Nifty50'].pct_change()
    
    # Rolling Volatility (21 days ~ 1 month)
    df['Nifty50_Vol'] = df['Nifty50_Ret'].rolling(window=21).std()
    
    # IndiaVIX (Use Absolute value or Change?) 
    # VIX is already a volatility measure, so we use it directly or its change.
    # Let's use the raw level to detect "High Fear" regimes.
    
    # Clean Data
    df.dropna(inplace=True)
    
    # Select features for HMM
    # We use: Nifty Returns, Nifty Volatility
    # Optional: You can add USD_INR or Gold if you want more complexity
    hmm_features = df[['Nifty50_Ret', 'Nifty50_Vol']].copy()
    
    # Save Feature Set
    output_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv')
    hmm_features.to_csv(output_path)
    
    # 3. Train/Fit Scaler (Important for HMM consistency)
    scaler = StandardScaler()
    scaler.fit(hmm_features)
    joblib.dump(scaler, os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
    
    print(f"✅ HMM Features saved to {output_path}")

def prepare_asset_returns():
    """
    Calculates Log Returns for ALL assets (Stocks + Crypto).
    """
    print("--- Calculating Asset Returns ---")
    
    # 1. Load Stocks
    stock_path = os.path.join(config.RAW_DATA_DIR, 'nifty_assets_raw.csv')
    if not os.path.exists(stock_path):
        print("❌ Stock data missing.")
        return
    stocks_df = pd.read_csv(stock_path, index_col=0, parse_dates=True)

    # 2. Load Crypto (if exists)
    crypto_path = os.path.join(config.RAW_DATA_DIR, 'crypto_assets_raw.csv')
    combined_df = stocks_df
    
    if os.path.exists(crypto_path):
        print("   -> Merging Crypto Data...")
        crypto_df = pd.read_csv(crypto_path, index_col=0, parse_dates=True)
        # Merge: Outer join ensures we keep crypto weekends (though we might drop them later based on backtest logic)
        combined_df = stocks_df.join(crypto_df, how='outer')
    
    # 3. Handle Missing Data (The "Weekend Gap")
    # Crypto trades on Sat/Sun, Stocks don't.
    # If we have NaNs for stocks on weekends, we Forward Fill (price didn't change).
    combined_df.ffill(inplace=True)
    
    # 4. Calculate Log Returns
    # Formula: ln(Price_t / Price_t-1)
    log_returns = np.log(combined_df / combined_df.shift(1))
    
    # Drop the first row (NaN)
    log_returns.dropna(how='all', inplace=True)
    
    # Save
    output_path = os.path.join(config.PROCESSED_DATA_DIR, 'assets_log_returns.csv')
    log_returns.to_csv(output_path)
    print(f"✅ Asset Returns saved to {output_path} (Cols: {log_returns.shape[1]})")

if __name__ == "__main__":
    prepare_hmm_dataset()
    prepare_asset_returns()