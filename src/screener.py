# src/screener.py
import pandas as pd
import numpy as np
import os
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class Screener:
    def __init__(self):
        # Load Returns
        self.returns = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'assets_log_returns.csv'), 
                                   parse_dates=['Date'], index_col='Date')
        
        # Load Nifty 50 (Benchmark) for Relative Strength
        self.hmm_data = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), 
                                    parse_dates=['Date'], index_col='Date')
        
        # Align Dates
        common_idx = self.returns.index.intersection(self.hmm_data.index)
        self.returns = self.returns.loc[common_idx]
        self.nifty_ret = self.hmm_data.loc[common_idx, 'Nifty50_Ret']

    def calculate_metrics(self, window_momentum=126, window_vol=252):
        """
        Calculates Momentum (Return) and Volatility (Risk)
        """
        print("Calculating Factor Scores...")
        
        # 1. Momentum (6-Month Log Return)
        momentum = self.returns.rolling(window=window_momentum).sum()
        
        # 2. Annualized Volatility
        # Std Dev * Sqrt(252) to annualize
        volatility = self.returns.rolling(window=window_vol).std() * np.sqrt(252)
        
        return momentum, volatility

    def filter_junk(self, vol_df, threshold=0.60):
        """
        Returns a Boolean DataFrame: True if stock is SAFE (Vol < 60%), False if RISKY.
        """
        # If Volatility is NaN (not enough history), we consider it unsafe
        is_safe = (vol_df < threshold) & (vol_df.notna())
        return is_safe

    def run_screener(self):
        print("--- Running Quality-Momentum Screener ---")
        
        mom, vol = self.calculate_metrics()
        
        # 1. Apply Junk Filter
        # Creates a mask of safe stocks
        safe_mask = self.filter_junk(vol)
        
        # 2. Rank by Momentum (Higher is better)
        # We only rank stocks that passed the safety filter
        # unsafe stocks get set to NaN momentum so they drop to bottom
        filtered_mom = mom.where(safe_mask, other=np.nan)
        
        # Rank: 1 = Best Momentum, 100 = Worst
        ranks = filtered_mom.rank(axis=1, ascending=False)
        
        # 3. Save Ranks
        save_path = os.path.join(config.PROCESSED_DATA_DIR, 'screener_ranks.csv')
        ranks.to_csv(save_path)
        
        # 4. Save Volatility (For Bear Defense selection)
        # For Defense, we want LOW Volatility (Rank 1 = Lowest Vol)
        defense_ranks = vol.rank(axis=1, ascending=True)
        defense_path = os.path.join(config.PROCESSED_DATA_DIR, 'defense_ranks.csv')
        defense_ranks.to_csv(defense_path)

        print(f" Screener Complete.")
        print(f" Ranks saved to {save_path}")
        print(f" Defense Ranks saved to {defense_path}")
        
        # Validation: Check latest Top 3
        print("\n--- Latest Top 3 Momentum Picks (Safe) ---")
        latest = ranks.iloc[-1].sort_values().head(3)
        print(latest)

if __name__ == "__main__":
    s = Screener()
    s.run_screener()