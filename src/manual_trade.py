# src/manual_trade.py
import json
import os
import sys
import pandas as pd
import yfinance as yf
from datetime import date, timedelta

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

PORTFOLIO_FILE = os.path.join(config.DATA_DIR, 'portfolio_state.json')
FRICTION_RATE = 0.0015

def get_auto_price(ticker):
    """
    Tries to get the latest price from:
    1. Yahoo Finance (Live/Real-time)
    2. Local Data (Fallback)
    """
    print(f"   🔍 Fetching price for {ticker}...")
    
    # 1. Try Yahoo Finance (Best for current market rates)
    try:
        data = yf.Ticker(ticker).history(period="5d") # 5d lookback handles weekends/holidays
        if not data.empty:
            live_price = data['Close'].iloc[-1]
            print(f"   ✅ Yahoo Finance Source: ₹{live_price:,.2f}")
            return live_price
    except Exception as e:
        print(f"   ⚠️ Yahoo Finance failed: {e}")

    # 2. Try Local Data (Fallback)
    try:
        stock_path = os.path.join(config.RAW_DATA_DIR, 'nifty_assets_raw.csv')
        if os.path.exists(stock_path):
            df = pd.read_csv(stock_path, index_col=0, parse_dates=True)
            if ticker in df.columns:
                local_price = df[ticker].iloc[-1]
                print(f"   ✅ Local Database Source: ₹{local_price:,.2f}")
                return local_price
    except Exception:
        pass

    return None

def manual_trade():
    print("\n" + "="*40)
    print("🛠️  MANUAL TRADE OVERRIDE (AUTO-PRICED)")
    print("="*40)
    
    if not os.path.exists(PORTFOLIO_FILE):
        print("❌ Portfolio file not found. Run live_trader.py first.")
        return

    with open(PORTFOLIO_FILE, 'r') as f:
        portfolio = json.load(f)

    print(f"💵 Cash Available: ₹{portfolio['cash']:,.2f}")
    
    # --- INPUTS ---
    ticker = input("Enter Ticker (e.g., RELIANCE.NS): ").strip().upper()
    action = input("Action (BUY/SELL): ").strip().upper()
    
    # --- AUTO PRICE FETCH ---
    fetched_price = get_auto_price(ticker)
    
    final_price = 0.0
    if fetched_price:
        # Prompt user: Press Enter to accept, or type to override
        override = input(f"Use Price ₹{fetched_price:.2f}? (Press Enter to Accept, or type value): ")
        if override.strip() == "":
            final_price = fetched_price
        else:
            try:
                final_price = float(override)
            except ValueError:
                print("❌ Invalid price entered.")
                return
    else:
        # If fetch failed completely, force manual input
        try:
            final_price = float(input("⚠️ Could not fetch price. Enter manually: "))
        except ValueError:
            print("❌ Invalid number.")
            return

    try:
        qty = float(input("Quantity: "))
    except ValueError:
        print("❌ Invalid quantity.")
        return

    # --- CALCULATION ---
    total_cost = qty * final_price
    friction = total_cost * FRICTION_RATE
    
    if action == "BUY":
        final_amount = total_cost + friction
        print("\n" + "-"*30)
        print(f"📉 ORDER SUMMARY: BUY {ticker}")
        print(f"   Qty      : {qty}")
        print(f"   Price    : ₹{final_price:,.2f}")
        print(f"   Friction : ₹{friction:,.2f}")
        print(f"   TOTAL    : ₹{final_amount:,.2f}")
        print("-" * 30)
        
        if portfolio['cash'] >= final_amount:
            confirm = input("✅ Confirm Execution? (y/n): ")
            if confirm.lower() == 'y':
                portfolio['cash'] -= final_amount
                
                if ticker not in portfolio['holdings']:
                    portfolio['holdings'][ticker] = {'qty': 0, 'avg_price': 0}
                
                # Weighted Average Price Logic
                old_qty = portfolio['holdings'][ticker]['qty']
                old_avg = portfolio['holdings'][ticker]['avg_price']
                new_avg = ((old_qty * old_avg) + (qty * final_price)) / (old_qty + qty)
                
                portfolio['holdings'][ticker]['qty'] += qty
                portfolio['holdings'][ticker]['avg_price'] = new_avg
                
                # Log History
                if 'history' not in portfolio: portfolio['history'] = []
                portfolio['history'].append({
                    "date": str(date.today()),
                    "ticker": ticker,
                    "action": "MANUAL_BUY",
                    "qty": qty,
                    "price": final_price
                })
                print("🚀 Trade Executed.")
        else:
            print(f"❌ Insufficient Funds! Short by ₹{final_amount - portfolio['cash']:,.2f}")

    elif action == "SELL":
        revenue = total_cost - friction
        current_qty = portfolio['holdings'].get(ticker, {}).get('qty', 0)
        
        print("\n" + "-"*30)
        print(f"📈 ORDER SUMMARY: SELL {ticker}")
        print(f"   Qty      : {qty}")
        print(f"   Price    : ₹{final_price:,.2f}")
        print(f"   Friction : ₹{friction:,.2f}")
        print(f"   REVENUE  : ₹{revenue:,.2f}")
        print("-" * 30)

        if current_qty >= qty:
            confirm = input("✅ Confirm Execution? (y/n): ")
            if confirm.lower() == 'y':
                portfolio['cash'] += revenue
                portfolio['holdings'][ticker]['qty'] -= qty
                
                if portfolio['holdings'][ticker]['qty'] <= 0.00001:
                    del portfolio['holdings'][ticker]
                
                if 'history' not in portfolio: portfolio['history'] = []
                portfolio['history'].append({
                    "date": str(date.today()),
                    "ticker": ticker,
                    "action": "MANUAL_SELL",
                    "qty": qty,
                    "price": final_price
                })
                print("🚀 Trade Executed.")
        else:
            print(f"❌ Not enough shares! You own {current_qty}.")

    # Save
    with open(PORTFOLIO_FILE, 'w') as f:
        json.dump(portfolio, f, indent=4)

if __name__ == "__main__":
    manual_trade()