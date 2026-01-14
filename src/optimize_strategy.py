# src/optimize_strategy.py
import pandas as pd
import numpy as np
import joblib
import itertools
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class StrategyOptimizer:
    def __init__(self):
        self.model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
        self.scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
        
        # Load Data Once
        self.features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), 
                                    parse_dates=['Date'], index_col='Date')
        
        # Pre-calculate probabilities to speed up the loop
        X_scaled = self.scaler.transform(self.features.values)
        self.probs = self.model.predict_proba(X_scaled)[:, 1] # Bear Probabilities
        
        # Market Returns
        self.market_ret = self.features['Nifty50_Ret'].values
        self.gold_ret = np.full_like(self.market_ret, 0.00023) # Simulated Gold (6% annual)

    def test_combination(self, buy_thresh, sell_thresh):
        """
        buy_thresh: If Bear Prob < this, BUY Stocks (Enter Bull)
        sell_thresh: If Bear Prob > this, SELL Stocks (Enter Bear)
        """
        signals = np.zeros(len(self.market_ret))
        current_signal = 0 # Start Bull
        
        # Vectorized loop is hard for sticky logic, using fast loop
        bear_probs = self.probs
        
        for i in range(len(bear_probs)):
            p_bear = bear_probs[i]
            
            if current_signal == 0: # In Stocks
                # Only sell if conviction is HIGH (Paranoia check)
                if p_bear > sell_thresh:
                    current_signal = 1
            else: # In Gold
                # Only buy back if conviction is safe
                if p_bear < buy_thresh:
                    current_signal = 0
            
            signals[i] = current_signal
            
        # Shift signals (Trade at Close, Return next day)
        trade_signal = np.roll(signals, 1)
        trade_signal[0] = 0
        
        # Calc Returns
        # 0 = Stock, 1 = Gold
        strategy_ret = np.where(trade_signal == 0, self.market_ret, self.gold_ret)
        
        # Costs (Approx 0.1% per trade)
        trades = np.abs(np.diff(trade_signal, prepend=0))
        strategy_ret = strategy_ret - (trades * 0.001)
        
        # Metrics
        cum_ret = np.exp(np.cumsum(strategy_ret))
        total_return = (cum_ret[-1] - 1) * 100
        
        # Max Drawdown
        roll_max = np.maximum.accumulate(cum_ret)
        drawdown = (cum_ret - roll_max) / roll_max
        max_dd = np.min(drawdown) * 100
        
        return total_return, max_dd, np.sum(trades)

    def run_grid_search(self):
        print("--- Tuning Strategy Thresholds ---")
        
        # Define the Grid
        # We want to test:
        # Buy Back when Bear Prob is: 0.2, 0.3, 0.4, 0.5
        # Sell when Bear Prob is: 0.6, 0.7, 0.8, 0.9, 0.95 (Wait for REAL crash)
        
        buy_thresholds = [0.2, 0.3, 0.4, 0.5]
        sell_thresholds = [0.6, 0.7, 0.8, 0.9, 0.95]
        
        results = []
        
        print(f"{'Buy <':<10} {'Sell >':<10} {'Return %':<12} {'Max DD %':<12} {'Trades'}")
        print("-" * 55)
        
        for buy, sell in itertools.product(buy_thresholds, sell_thresholds):
            if buy >= sell: continue # Invalid case
            
            ret, dd, trades = self.test_combination(buy, sell)
            results.append((buy, sell, ret, dd, trades))
            print(f"{buy:<10} {sell:<10} {ret:<12.2f} {dd:<12.2f} {int(trades)}")
            
        # Find Best by Return
        best_ret = sorted(results, key=lambda x: x[2], reverse=True)[0]
        # Find Best "Risk-Adjusted" (Return / Drawdown) - Calmar Ratio Proxy
        best_ratio = sorted(results, key=lambda x: x[2]/abs(x[3]), reverse=True)[0]
        
        print("\n" + "="*40)
        print("OPTIMIZATION RESULTS")
        print("="*40)
        print(f"Benchmark (Nifty): ~240%")
        print(f"\n🏆 Highest Return Strategy:")
        print(f"   Settings: Buy if BearProb < {best_ret[0]}, Sell if BearProb > {best_ret[1]}")
        print(f"   Return: {best_ret[2]:.2f}%")
        print(f"   Max DD: {best_ret[3]:.2f}%")
        print(f"   Trades: {int(best_ret[4])}")
        
        print(f"\n🛡️ Best Risk-Adjusted Strategy (Calmar):")
        print(f"   Settings: Buy if BearProb < {best_ratio[0]}, Sell if BearProb > {best_ratio[1]}")
        print(f"   Return: {best_ratio[2]:.2f}%")
        print(f"   Max DD: {best_ratio[3]:.2f}%")

if __name__ == "__main__":
    opt = StrategyOptimizer()
    opt.run_grid_search()