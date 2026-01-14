# src/benchmark_manager.py
import json
import os
import sys
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import date, datetime, timedelta

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

BENCHMARK_FILE = os.path.join(config.DATA_DIR, 'benchmark_state.json')
START_DATE = "2025-12-28" 
INITIAL_CAPITAL = 200000.0

def update_benchmark():
    print("\n" + "-"*50)
    print("📉 BENCHMARK MANAGER (DAISY-CHAIN MODE)")
    print("-"*50)
    
    # 1. Load History (To preserve your manual drops)
    existing_history = {}
    if os.path.exists(BENCHMARK_FILE):
        try:
            with open(BENCHMARK_FILE, 'r') as f:
                existing_history = json.load(f).get('history', {})
        except: pass

    # 2. Fetch Live Data (For calculating Daily % Change)
    today = date.today()
    fetch_start = pd.to_datetime(START_DATE) - timedelta(days=7)
    
    # We get returns, not absolute prices, to chain them
    daily_returns = pd.Series(dtype=float)
    
    try:
        df = yf.download("^NSEI", start=fetch_start, end=today + timedelta(days=1), progress=False)
        if isinstance(df.columns, pd.MultiIndex): 
            try: df = df.xs('Close', axis=1, level=0) 
            except: df = df.iloc[:, 0]
        elif 'Close' in df.columns: df = df['Close']
        else: df = df.iloc[:, 0]
        
        if isinstance(df, pd.DataFrame): df = df.iloc[:, 0]
        
        # Calculate Daily % Change
        daily_returns = df.pct_change().fillna(0)
        daily_returns.index = pd.to_datetime(daily_returns.index).normalize()
        
    except: pass

    # 3. Rebuild the Chain
    # We walk forward day-by-day.
    # If a manual entry exists in JSON, we LOCK that value.
    # If NOT, we apply the market's % change to YESTERDAY'S value.
    
    current_val = INITIAL_CAPITAL
    full_range = pd.date_range(start=START_DATE, end=today, freq='D')
    
    new_history = {}
    
    for day in full_range:
        day_str = day.strftime('%Y-%m-%d')
        
        # A. Check for Manual Override (The "Truth")
        # We trust the JSON file if it has an entry for this specific day
        # BUT we only trust it if it was explicitly set (we use a simple heuristic here 
        # or just assume if it's in the old file, it might be manual).
        # BETTER LOGIC: If we are rebuilding, we re-calculate UNLESS it's a known manual override date.
        # Since we can't tag them, we will assume:
        # If the day is in the past (before today), trust the file.
        # If it's today, we calculate fresh.
        
        if day_str in existing_history and day.date() < today:
            current_val = existing_history[day_str]
        
        elif day in daily_returns.index:
            # Apply Real Market Move to *Current Simulated Value*
            move = daily_returns.loc[day]
            current_val = current_val * (1 + move)
            
        # Else: Market Closed/No Data -> Value stays Flat (current_val remains same)
        
        new_history[day_str] = current_val

    # 4. Interactive Update for TODAY
    today_str = today.strftime('%Y-%m-%d')
    print(f"📊 Value for {today_str}: ₹{new_history[today_str]:,.2f}")
    
    # Detect if flat (Simulation Mode)
    prev_day_str = (today - timedelta(days=1)).strftime('%Y-%m-%d')
    if new_history.get(prev_day_str) == new_history[today_str]:
        print(f"⚠️  Benchmark is flat vs yesterday.")
        choice = input(f"   >> Enter Nifty % change for TODAY ({today_str}) (e.g. -0.5) or Enter to skip: ").strip()
        
        if choice:
            try:
                pct = float(choice)
                # Apply change to PREVIOUS day's value
                prev_val = new_history.get(prev_day_str, INITIAL_CAPITAL)
                new_val = prev_val * (1 + (pct / 100))
                new_history[today_str] = new_val
                print(f"   ✅ Manual Update: ₹{new_val:,.2f}")
            except:
                print("   ❌ Invalid input.")

    # 5. Save
    state = {
        "initial_capital": INITIAL_CAPITAL,
        "start_date": START_DATE,
        "history": new_history
    }
    
    with open(BENCHMARK_FILE, 'w') as f:
        json.dump(state, f, indent=4)
        
    print(f"💾 Saved. Latest: ₹{new_history[today_str]:,.2f}")

if __name__ == "__main__":
    update_benchmark()