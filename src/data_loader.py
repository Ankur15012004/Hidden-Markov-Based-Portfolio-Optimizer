# src/data_loader.py
import yfinance as yf
import pandas as pd
import os
import sys
import time

# Add the root directory to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def _extract_series_safely(df):
    """
    Helper: Given a DataFrame of prices (Open, High, Low, Close...), 
    return the best 'Close' series.
    """
    # 1. Try Adjusted Close (Best for backtesting)
    if 'Adj Close' in df.columns:
        return df['Adj Close']
    
    # 2. Try Close (Fallback)
    if 'Close' in df.columns:
        return df['Close']
        
    return None

def fetch_data(tickers, start_date, end_date=None, label="Data"):
    """
    Fetches data for a list of tickers safely using BATCHING and RETRY logic.
    """
    print(f"Fetching {label} ({len(tickers)} tickers)...")
    
    all_batches = []
    chunk_size = 20  # Download 20 at a time
    
    # Track which tickers failed so we can retry them
    failed_tickers = []
    
    # --- PHASE 1: BATCH DOWNLOAD ---
    for i in range(0, len(tickers), chunk_size):
        batch_tickers = tickers[i:i + chunk_size]
        print(f"   [Batch {i//chunk_size + 1}] Downloading {len(batch_tickers)} tickers...")
        
        try:
            # DOWNLOAD
            raw_batch = yf.download(batch_tickers, start=start_date, end=end_date, progress=False, group_by='ticker')
            
            if raw_batch.empty:
                print(f"   [Warning] Batch returned empty. Marking for retry.")
                failed_tickers.extend(batch_tickers)
                continue

            # TIMEZONE FIX
            if raw_batch.index.tz is not None:
                raw_batch.index = raw_batch.index.tz_localize(None)

            # EXTRACT & VALIDATE
            batch_clean = pd.DataFrame(index=raw_batch.index)
            
            # Identify which tickers actually came back in the response
            # (Yahoo sometimes silently drops tickers from the columns if they fail)
            if isinstance(raw_batch.columns, pd.MultiIndex):
                downloaded_tickers = set(raw_batch.columns.get_level_values(0))
            else:
                downloaded_tickers = set(raw_batch.columns) if not raw_batch.empty else set()
                
            # Detect missing tickers in this batch
            missing_in_batch = [t for t in batch_tickers if t not in downloaded_tickers]
            if missing_in_batch:
                failed_tickers.extend(missing_in_batch)

            # Process the successful ones
            for ticker in batch_tickers:
                if ticker in downloaded_tickers:
                    try:
                        ticker_df = None
                        if isinstance(raw_batch.columns, pd.MultiIndex):
                            ticker_df = raw_batch[ticker]
                        elif len(batch_tickers) == 1:
                            ticker_df = raw_batch
                        
                        if ticker_df is not None:
                            series = _extract_series_safely(ticker_df)
                            if series is not None:
                                batch_clean[ticker] = series
                            else:
                                failed_tickers.append(ticker) # Found ticker but no Close price
                    except Exception:
                        failed_tickers.append(ticker) # Error processing this specific ticker

            all_batches.append(batch_clean)
            time.sleep(1.0) # Be polite to API
            
        except Exception as e:
            print(f"   [Error] Batch failed: {e}")
            failed_tickers.extend(batch_tickers)

    # --- PHASE 2: RETRY LOGIC (The Safety Net) ---
    if failed_tickers:
        # Remove duplicates
        failed_tickers = list(set(failed_tickers))
        print(f"   ⚠️ Retrying {len(failed_tickers)} failed tickers (Anti-Ghosting Protocol)...")
        time.sleep(2.0) # Take a breath
        
        try:
            retry_data = yf.download(failed_tickers, start=start_date, end=end_date, progress=False, group_by='ticker')
            
            if not retry_data.empty:
                if retry_data.index.tz is not None:
                    retry_data.index = retry_data.index.tz_localize(None)
                
                retry_clean = pd.DataFrame(index=retry_data.index)
                
                for ticker in failed_tickers:
                    try:
                        t_df = None
                        if isinstance(retry_data.columns, pd.MultiIndex):
                            if ticker in retry_data.columns.get_level_values(0):
                                t_df = retry_data[ticker]
                        elif len(failed_tickers) == 1:
                            t_df = retry_data
                        
                        if t_df is not None:
                            series = _extract_series_safely(t_df)
                            if series is not None:
                                retry_clean[ticker] = series
                    except:
                        pass
                
                if not retry_clean.empty:
                    all_batches.append(retry_clean)
                    print(f"   ✅ Recovered data for {retry_clean.shape[1]} tickers!")
            else:
                print("   ❌ Retry failed. Assets may be delisted or API is blocking.")

        except Exception as e:
            print(f"   ❌ Retry crashed: {e}")

    # --- COMBINE & CLEANUP ---
    if not all_batches:
        print(f"[CRITICAL] No data fetched for {label}.")
        return pd.DataFrame()

    clean_data = pd.concat(all_batches, axis=1)

    # 1. Drop completely empty columns
    clean_data.dropna(axis=1, how='all', inplace=True)

    # 2. Smart IPO Filter (Drop assets with < 70% valid data)
    if clean_data.isnull().values.any():
        threshold = 0.3 # Max 30% missing allowed
        limit = len(clean_data) * threshold
        nan_counts = clean_data.isnull().sum()
        
        tickers_to_drop = nan_counts[nan_counts > limit].index.tolist()
        if tickers_to_drop:
            print(f"   [Smart Filter] Dropping {len(tickers_to_drop)} too-young assets:")
            print(f"      -> {tickers_to_drop[:5]} ...")
            clean_data.drop(columns=tickers_to_drop, inplace=True)
        
        # 3. Final Fill
        clean_data.ffill(inplace=True)
        clean_data.bfill(inplace=True)
    
    return clean_data

def run_pipeline():
    print("🚀 STARTING DAILY QUANT ROUTINE")
    print(f"📅 Date: {pd.Timestamp.now()}")
    print("="*60)
    
    # 1. Macro Data
    macro_tickers = list(config.MACRO_TICKERS.keys())
    macro_df = fetch_data(macro_tickers, config.START_DATE, label="Macro Indicators")
    if not macro_df.empty:
        rename_map = {k: v for k, v in config.MACRO_TICKERS.items() if k in macro_df.columns}
        macro_df.rename(columns=rename_map, inplace=True)
        macro_path = os.path.join(config.RAW_DATA_DIR, 'macro_data.csv')
        macro_df.to_csv(macro_path)
        print(f" ✅ Saved Macro Data to {macro_path}")

    # 2. Equity Assets
    stock_universe = list(set(
        config.nifty50_tickers + 
        config.nifty_mid_caps_30 + 
        config.nifty_small_caps_20 + 
        config.hedge_instrument
    ))
    
    stocks_df = fetch_data(stock_universe, config.START_DATE, label="Stocks & ETFs")
    if not stocks_df.empty:
        assets_path = os.path.join(config.RAW_DATA_DIR, 'nifty_assets_raw.csv')
        stocks_df.to_csv(assets_path)
        print(f" ✅ Saved Stock Data ({stocks_df.shape[1]} tickers) to {assets_path}")

    # 3. Crypto Assets
    crypto_universe = config.CRYPTO_TICKERS
    crypto_df = fetch_data(crypto_universe, config.START_DATE, label="Crypto Assets")
    if not crypto_df.empty:
        crypto_path = os.path.join(config.RAW_DATA_DIR, 'crypto_assets_raw.csv')
        crypto_df.to_csv(crypto_path)
        print(f" ✅ Saved Crypto Data to {crypto_path}")

    print("\n[SUCCESS] Data Ingestion Pipeline Complete.")

if __name__ == "__main__":
    run_pipeline()