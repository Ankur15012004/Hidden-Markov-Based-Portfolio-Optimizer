# src/backtest_proxy.py
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class ProxyBacktester:
    def __init__(self, transaction_cost=0.001):
        self.transaction_cost = transaction_cost
        self.model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
        self.scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))

    def generate_buffered_signals(self, df, lower_thresh=0.5, upper_thresh=0.7):
        """
        Adjusted Buffer: 0.4 / 0.6 (Slightly faster reaction than 0.3/0.7)
        """
        X_scaled = self.scaler.transform(df.values)
        probs = self.model.predict_proba(X_scaled)
        bear_prob = probs[:, 1] 
        
        signals = np.zeros(len(df))
        current_signal = 0 
        
        for i in range(len(df)):
            p_bear = bear_prob[i]
            if current_signal == 0: 
                if p_bear > upper_thresh: current_signal = 1
            else: 
                if p_bear < lower_thresh: current_signal = 0
            signals[i] = current_signal
        return signals

    def run(self):
        print("--- Running CORRECTED Proxy Backtest (Nifty 50) ---")
        
        # 1. Load Data
        features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), 
                               parse_dates=['Date'], index_col='Date')
        
        # 2. THE FIX: Use Nifty Returns directly (Apples to Apples)
        # Nifty50_Ret is already in hmm_features.csv
        market_returns = features['Nifty50_Ret']
        
        # 3. Simulate Gold (Safe Asset)
        # If we don't have Gold data aligned perfectly, assume 6% annual return (daily: 0.00023)
        # This removes data noise for the proof-of-concept
        gold_returns = pd.Series(0.00023, index=market_returns.index)

        # 4. Generate Signals
        raw_signals = self.generate_buffered_signals(features)
        
        # 5. Calculate PnL
        trade_signal = pd.Series(raw_signals, index=features.index).shift(1).fillna(0)
        
        # Strategy: Signal 0 -> Nifty, Signal 1 -> Gold
        strategy_ret = np.where(trade_signal == 0, market_returns, gold_returns)
        
        # Costs
        trades = trade_signal.diff().abs().fillna(0)
        strategy_ret = strategy_ret - (trades * self.transaction_cost)
        
        # 6. Cumulative Growth
        cum_strategy = np.exp(np.cumsum(strategy_ret))
        cum_benchmark = np.exp(np.cumsum(market_returns))
        
        # 7. Metrics
        total_ret_strat = (cum_strategy.iloc[-1] - 1) * 100
        total_ret_bench = (cum_benchmark.iloc[-1] - 1) * 100
        
        # Drawdown Calculation (The Real Alpha)
        roll_max = cum_strategy.cummax()
        drawdown = (cum_strategy - roll_max) / roll_max
        max_drawdown = drawdown.min() * 100
        
        bench_roll_max = cum_benchmark.cummax()
        bench_dd = (cum_benchmark - bench_roll_max) / bench_roll_max
        bench_max_dd = bench_dd.min() * 100
        
        print(f"\nRESULTS (HMM vs Nifty 50 Index):")
        print(f"Strategy Return:   {total_ret_strat:.2f}%")
        print(f"Benchmark Return:  {total_ret_bench:.2f}%")
        print(f"Strategy Max DD:   {max_drawdown:.2f}%  (Protection)")
        print(f"Benchmark Max DD:  {bench_max_dd:.2f}%  (Risk)")
        print(f"Total Trades:      {int(trades.sum())}")
        
        # 8. Plot
        plt.figure(figsize=(12, 6))
        plt.plot(cum_strategy, label='HMM Strategy', color='purple', linewidth=2)
        plt.plot(cum_benchmark, label='Nifty 50 Index', color='grey', alpha=0.5)
        
        plt.title("The True Test: HMM Strategy vs Nifty 50 Index")
        plt.ylabel("Growth of $1")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        save_path = os.path.join(config.BASE_DIR, 'proxy_backtest_corrected.png')
        plt.savefig(save_path)
        print(f"Chart saved to {save_path}")
        plt.show()

if __name__ == "__main__":
    bt = ProxyBacktester()
    bt.run()