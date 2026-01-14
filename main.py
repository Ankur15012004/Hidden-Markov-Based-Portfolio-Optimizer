# main.py
import pandas as pd
import numpy as np
import os
import joblib  # <--- CRITICAL FIX: Use joblib to load the model
import config  # <--- CRITICAL FIX: Direct import since main.py is in root

class PortfolioManager:
    def __init__(self):
        print("Initializing Alpha Engine...")
        
        # FIX 1: Load Model & Scaler using joblib (Matches how we saved them)
        self.hmm_model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
        self.scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
        
        # Load Ranks (These are CSVs, so pd.read_csv is correct)
        self.screener_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'screener_ranks.csv'), index_col=0)
        self.defense_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'defense_ranks.csv'), index_col=0)
        
        # Load Data for Regime Detection
        self.hmm_features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), 
                                        parse_dates=['Date'], index_col='Date')

    def detect_regime(self):
        """
        Returns: 'BULL' or 'BEAR' based on latest data and 0.5/0.7 Thresholds.
        """
        # Get latest data point
        latest_data = self.hmm_features.iloc[[-1]].values
        latest_scaled = self.scaler.transform(latest_data)
        
        # Get Probabilities
        probs = self.hmm_model.predict_proba(latest_scaled)[0]
        bear_prob = probs[1] # Assuming Regime 1 is Bear
        
        print(f"Latest Bear Probability: {bear_prob:.2%}")
        
        # HYSTERESIS LOGIC (0.5 / 0.7 Rule)
        if bear_prob > 0.7:
            return "BEAR"
        elif bear_prob < 0.5:
            return "BULL"
        else:
            return "NEUTRAL" 

    def get_top_picks(self, rank_df, ticker_list, top_n):
        """
        Filters the global rank list to find the best stocks WITHIN a specific bucket.
        """
        # Get latest ranks
        latest_ranks = rank_df.iloc[-1].dropna()
        
        # Filter: Keep only tickers that are in the requested list (e.g., Nifty 50)
        valid_tickers = [t for t in latest_ranks.index if t in ticker_list]
        
        # Sort by Rank (1 is Best)
        subset_ranks = latest_ranks[valid_tickers].sort_values()
        
        # Pick Top N
        picks = subset_ranks.head(top_n).index.tolist()
        return picks

    def generate_bull_portfolio(self):
        print("\n--- Generating BULL Portfolio (Aggressive) ---")
        
        # 1. Fixed Assets
        print(f"1. Crypto (BTC):  15%  (Hold {config.CRYPTO_TICKERS[0]})")
        print(f"2. Gold:          5%  (Hold {config.hedge_instrument[0]})")
        
        # 2. Equity Buckets (The Quota System)
        # Large Cap (7 Stocks)
        large_picks = self.get_top_picks(self.screener_ranks, config.nifty50_tickers, 7)
        # Mid Cap (5 Stocks)
        mid_picks = self.get_top_picks(self.screener_ranks, config.nifty_mid_caps_30, 5)
        # Small Cap (3 Stocks)
        small_picks = self.get_top_picks(self.screener_ranks, config.nifty_small_caps_20, 3)
        
        print("\n3. Equity Allocation (80% Total):")
        print("   [Large Cap - Defenders] (40% Total / 5.7% each):")
        print(f"   -> {', '.join(large_picks)}")
        
        print("   [Mid Cap - Midfielders] (24% Total / 4.8% each):")
        print(f"   -> {', '.join(mid_picks)}")
        
        print("   [Small Cap - Strikers]  (16% Total / 5.3% each):")
        print(f"   -> {', '.join(small_picks)}")

    def generate_bear_portfolio(self):
        print("\n--- Generating BEAR Portfolio (Fortress Mode) ---")
        
        # --- 1. Defensive Equity (The 12 Guardians) ---
        target_equity_weight = 0.40  # 40% Allocation
        num_stocks = 12
        weight_per_stock = target_equity_weight / num_stocks
        
        print(f"1. Defensive Stocks: {target_equity_weight:.0%} ({weight_per_stock:.1%} each)")
        
        # LOGIC: 
        # We pick the Top 12 stocks with the best 'Defense Score' (Low Volatility + Quality)
        # We restrict this to Nifty 50 only to avoid liquidity issues in a crash.
        safe_picks = self.get_top_picks(self.defense_ranks, config.nifty50_tickers, num_stocks)
        
        # Pretty print the list in rows of 4 for readability
        for i in range(0, len(safe_picks), 4):
            print(f"   -> {', '.join(safe_picks[i:i+4])}")
        
        # --- 2. Hedges (The Shield) ---
        # I strongly recommend removing BTC here as discussed (High Risk in crash)
        # and moving that 10% into Gold or Cash.
        
        print(f"2. Gold (Hedge):             40% (Hold {config.hedge_instrument[0]})")
        print(f"3. Cash/LiquidBeES:          20% (Hold {config.hedge_instrument[1]})")
        print(f"4. Crypto (BTC):             0%  (Too volatile for Bear mode)")

    def run_daily_update(self):
        print(f"Date: {self.hmm_features.index[-1].date()}")
        
        # --- RESTORED LOGIC (Brain is back in control) ---
        regime = self.detect_regime()
        print(f"Detected Regime: {regime}")
        
        if regime == "BULL" or regime == "NEUTRAL": 
            # In Neutral (0.5-0.7), we stay with Bull Portfolio
            self.generate_bull_portfolio()
        else:
            self.generate_bear_portfolio()

if __name__ == "__main__":
    pm = PortfolioManager()
    pm.run_daily_update()