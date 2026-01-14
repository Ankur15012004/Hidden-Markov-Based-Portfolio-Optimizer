# src/live_trader.py
import pandas as pd
import numpy as np
import os
import sys
import joblib
import json
from datetime import datetime, date

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

# --- CONFIGURATION ---
PORTFOLIO_FILE = os.path.join(config.DATA_DIR, 'portfolio_state.json')
INITIAL_CAPITAL = 200000.0  # 2 Lakhs
FRICTION_RATE = 0.0015      # 0.15% (STT + Brokerage)

class LiveTrader:
    def __init__(self):
        self.load_portfolio()
        self.load_models()
    
    def load_portfolio(self):
        if os.path.exists(PORTFOLIO_FILE):
            with open(PORTFOLIO_FILE, 'r') as f:
                self.portfolio = json.load(f)
            if 'nav_history' not in self.portfolio:
                self.portfolio['nav_history'] = {}
            print("✅ Portfolio State Loaded.")
        else:
            print("🆕 No portfolio found. Initializing new Fund...")
            self.portfolio = {
                "cash": INITIAL_CAPITAL,
                "holdings": {}, 
                "history": [],
                "nav_history": {},
                "start_date": str(date.today())
            }
            self.save_portfolio()

    def save_portfolio(self):
        with open(PORTFOLIO_FILE, 'w') as f:
            json.dump(self.portfolio, f, indent=4)
        print("💾 Portfolio State Saved.")

    def load_models(self):
        try:
            self.hmm_model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
            self.scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
            self.screener_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'screener_ranks.csv'), index_col=0, parse_dates=True)
            self.defense_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'defense_ranks.csv'), index_col=0, parse_dates=True)
            self.hmm_features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), index_col=0, parse_dates=True)
            
            # Load Prices
            stock_path = os.path.join(config.RAW_DATA_DIR, 'nifty_assets_raw.csv')
            self.prices = pd.read_csv(stock_path, index_col=0, parse_dates=True)
            
            crypto_path = os.path.join(config.RAW_DATA_DIR, 'crypto_assets_raw.csv')
            if os.path.exists(crypto_path):
                print("🔗 Found Crypto Data. Merging into Pricing Engine...")
                crypto_df = pd.read_csv(crypto_path, index_col=0, parse_dates=True)
                self.prices = self.prices.combine_first(crypto_df)
                self.prices = self.prices.ffill()
                if 'BTC-INR' in self.prices.columns:
                    print("✅ BTC-INR successfully loaded.")
            
            print("✅ Models & Data Loaded.")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            sys.exit(1)

    def get_latest_price(self, ticker):
        if ticker in self.prices.columns:
            valid_prices = self.prices[ticker].dropna()
            if not valid_prices.empty:
                return valid_prices.iloc[-1]
        print(f"⚠️ Warning: No price data found for {ticker}")
        return 0.0

    def detect_regime(self):
        if self.hmm_features.empty: return "NEUTRAL", 0.5
        
        latest_data = self.hmm_features.iloc[[-1]] 
        latest_scaled = self.scaler.transform(latest_data)
        prob_bear = self.hmm_model.predict_proba(latest_scaled)[0][1]
        
        if prob_bear > 0.7: return "BEAR", prob_bear
        elif prob_bear < 0.5: return "BULL", prob_bear
        else: return "NEUTRAL", prob_bear

    def get_target_allocation(self, regime):
        target_weights = {}
        
        def get_picks(rank_df, universe, n):
            if rank_df.empty: return []
            last_rank_date = rank_df.index[-1]
            daily_ranks = rank_df.loc[last_rank_date]
            candidates = daily_ranks[daily_ranks.index.isin(universe)].dropna().sort_values()
            return candidates.head(n).index.tolist()

        if regime == "BULL" or regime == "NEUTRAL":
            print(f"🐂 Target Mode: BULL AGGRESSIVE")
            target_weights[config.CRYPTO_TICKERS[0]] = 0.15
            target_weights[config.hedge_instrument[0]] = 0.05
            
            picks_large = get_picks(self.screener_ranks, config.nifty50_tickers, 7)
            picks_mid = get_picks(self.screener_ranks, config.nifty_mid_caps_30, 5)
            picks_small = get_picks(self.screener_ranks, config.nifty_small_caps_20, 3)
            
            if picks_large: 
                for p in picks_large: target_weights[p] = 0.40 / len(picks_large)
            if picks_mid:
                for p in picks_mid: target_weights[p] = 0.24 / len(picks_mid)
            if picks_small:
                for p in picks_small: target_weights[p] = 0.16 / len(picks_small)
            
        else:
            # --- FORTRESS MODE (BEAR) ---
            print(f"🐻 Target Mode: BEAR DEFENSIVE (Fortress Mode)")
            target_weights[config.hedge_instrument[0]] = 0.40  # Gold 40%
            target_weights[config.hedge_instrument[1]] = 0.20  # Cash 20%
            target_weights[config.CRYPTO_TICKERS[0]] = 0.0     # Kill Crypto
            
            picks_safe = get_picks(self.defense_ranks, config.nifty50_tickers, 12)
            
            if picks_safe:
                print(f"   🛡️ Selected {len(picks_safe)} Defensive Guardians")
                for p in picks_safe: target_weights[p] = 0.40 / len(picks_safe)
            else:
                target_weights[config.hedge_instrument[1]] += 0.40
                
        return target_weights

    def run_dashboard(self):
        print("\n" + "="*50)
        print(f"📊 LIVE FUND MANAGER DASHBOARD | {date.today()}")
        print("="*50)
        
        total_holdings_val = 0
        current_holdings_val = {}
        
        print(f"\n--- 💰 Current Holdings ---")
        print(f"{'Asset':<15} | {'Qty':<8} | {'Price':<10} | {'Value':<12}")
        print("-" * 55)
        
        for ticker, data in self.portfolio['holdings'].items():
            qty = data['qty']
            price = self.get_latest_price(ticker)
            val = qty * price
            
            total_holdings_val += val
            current_holdings_val[ticker] = val
            
            qty_str = f"{qty:.6f}" if isinstance(qty, float) else f"{qty}"
            price_display = f"₹{price:<9.2f}" if price > 0 else "⚠️ ₹0.00"
            print(f"{ticker:<15} | {qty_str:<8} | {price_display} | ₹{val:<11.2f}")
            
        total_portfolio_value = self.portfolio['cash'] + total_holdings_val
        print("-" * 55)
        print(f"💵 Cash Balance : ₹{self.portfolio['cash']:,.2f}")
        print(f"💎 Total Value  : ₹{total_portfolio_value:,.2f}")
        
        # Log NAV
        self.portfolio['nav_history'][str(date.today())] = total_portfolio_value
        self.save_portfolio()
        print(f"✅ NAV for {date.today()} logged: ₹{total_portfolio_value:.2f}")

        # Regime & Trades
        regime, prob = self.detect_regime()
        print(f"\n--- 🧠 AI Brain Status ---")
        print(f"Detected Regime : {regime} (Bear Prob: {prob:.1%})")
        
        print(f"\n--- ⚖️ Rebalance Orders (Target vs Current) ---")
        target_weights = self.get_target_allocation(regime)
        
        print(f"{'Action':<6} | {'Ticker':<15} | {'Qty':<8} | {'Est. Cost':<12} | {'Friction':<10}")
        print("-" * 65)
        
        trades = []
        all_tickers = set(target_weights.keys()).union(set(current_holdings_val.keys()))
        
        for ticker in all_tickers:
            target_w = target_weights.get(ticker, 0.0) 
            current_val = current_holdings_val.get(ticker, 0.0)
            
            # --- FIX: EXACT SELL FOR 0 TARGET ---
            # If target is 0, we force sell EVERYTHING we have.
            # This avoids floating point errors (e.g. holding 0.0025 vs selling 0.00250001)
            current_qty = self.portfolio['holdings'].get(ticker, {}).get('qty', 0)
            
            if target_w == 0.0:
                # Force Sell All
                qty_diff = -current_qty
                price = self.get_latest_price(ticker)
                diff_val = qty_diff * price
            else:
                # Normal Calculation
                target_val = total_portfolio_value * target_w
                diff_val = target_val - current_val
                price = self.get_latest_price(ticker)
                if price > 0:
                    if ticker in config.CRYPTO_TICKERS:
                        qty_diff = round(diff_val / price, 6)
                    else:
                        qty_diff = int(diff_val / price)
                else:
                    qty_diff = 0

            # Threshold: Only trade if difference > ₹2000 OR if it's a complete liquidation
            is_liquidation = (target_w == 0.0 and abs(current_val) > 100)
            
            if price > 0 and (abs(diff_val) > 2000 or is_liquidation):
                if qty_diff != 0:
                    action = "BUY" if qty_diff > 0 else "SELL"
                    cost = abs(qty_diff * price)
                    friction = cost * FRICTION_RATE
                    
                    qty_display = f"{abs(qty_diff):.6f}" if isinstance(qty_diff, float) else f"{abs(qty_diff)}"
                    print(f"{action:<6} | {ticker:<15} | {qty_display:<8} | ₹{cost:<11.0f} | ₹{friction:<9.1f}")
                    trades.append((action, ticker, qty_diff, price, friction))

        if not trades:
            print("✅ Portfolio is Balanced.")
        else:
            self.execution_loop(trades)
            
    def execution_loop(self, trades):
        # Sort so SELLS happen before BUYS
        trades.sort(key=lambda x: x[0], reverse=True)

        print("-" * 65)
        choice = input("⚠️ Execute trades? (y/n): ")
        if choice.lower() == 'y':
            print("\nUpdating Portfolio...")
            for action, ticker, qty, price, friction in trades:
                cost = abs(qty * price)
                
                if action == "SELL":
                    sell_qty = abs(qty)
                    current_qty = self.portfolio['holdings'].get(ticker, {}).get('qty', 0)
                    
                    # --- FIX: TOLERANCE CHECK ---
                    # If we are trying to sell slightly more than we have (rounding error), clamp it.
                    if sell_qty > current_qty and (sell_qty - current_qty) < (current_qty * 0.01):
                        sell_qty = current_qty

                    if current_qty >= sell_qty:
                        revenue = (sell_qty * price) - friction
                        self.portfolio['cash'] += revenue
                        self.portfolio['holdings'][ticker]['qty'] -= sell_qty
                        
                        # Cleanup
                        if self.portfolio['holdings'][ticker]['qty'] <= 0.000001:
                            del self.portfolio['holdings'][ticker]
                        print(f" -> SOLD {sell_qty} {ticker}")
                    else:
                        print(f" -> ❌ ERROR: Not enough {ticker} to sell (Have {current_qty}, need {sell_qty}).")

                elif action == "BUY":
                    if self.portfolio['cash'] >= (cost + friction):
                        self.portfolio['cash'] -= (cost + friction)
                        if ticker not in self.portfolio['holdings']:
                            self.portfolio['holdings'][ticker] = {'qty': 0, 'avg_price': 0}
                        
                        old_qty = self.portfolio['holdings'][ticker]['qty']
                        old_avg = self.portfolio['holdings'][ticker]['avg_price']
                        new_avg = ((old_qty * old_avg) + (qty * price)) / (old_qty + qty)
                        
                        self.portfolio['holdings'][ticker]['qty'] += qty
                        self.portfolio['holdings'][ticker]['avg_price'] = new_avg
                        print(f" -> BOUGHT {qty} {ticker}")
                    else:
                        print(f" -> ❌ SKIPPED {ticker} (No Cash: Need ₹{cost:.0f}, Have ₹{self.portfolio['cash']:.0f})")

            # Final Save
            final_val = self.portfolio['cash'] + sum([d['qty']*self.get_latest_price(t) for t,d in self.portfolio['holdings'].items()])
            self.portfolio['nav_history'][str(date.today())] = final_val
            self.save_portfolio()
            print("✅ Done.")

if __name__ == "__main__":
    LiveTrader().run_dashboard()