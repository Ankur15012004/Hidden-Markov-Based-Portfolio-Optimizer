# src/backtest_final.py
import pandas as pd
import numpy as np
import os
import sys
import joblib
import matplotlib.pyplot as plt

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class TimeMachineBacktester:
    def __init__(self, start_balance=100000):
        print("--- Initializing Time Machine (2015-2025) ---")
        self.initial_balance = start_balance
        
        # Load Data
        self.hmm_features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), 
                                        parse_dates=['Date'], index_col='Date')
        self.returns = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'assets_log_returns.csv'), 
                                   parse_dates=['Date'], index_col='Date')
        
        # Load Models & Ranks
        self.hmm_model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
        self.scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
        self.screener_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'screener_ranks.csv'), index_col=0, parse_dates=True)
        self.defense_ranks = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'defense_ranks.csv'), index_col=0, parse_dates=True)

        # Align Data
        common_idx = self.returns.index.intersection(self.hmm_features.index).intersection(self.screener_ranks.index)
        self.returns = self.returns.loc[common_idx]
        self.hmm_features = self.hmm_features.loc[common_idx]
        self.screener_ranks = self.screener_ranks.loc[common_idx]
        self.defense_ranks = self.defense_ranks.loc[common_idx]

        print(f"Data Aligned. Range: {self.returns.index[0].date()} to {self.returns.index[-1].date()}")

    def get_regime(self, date):
        if date not in self.hmm_features.index: return "NEUTRAL"
        row = self.hmm_features.loc[[date]]
        row_scaled = self.scaler.transform(row)
        prob_bear = self.hmm_model.predict_proba(row_scaled)[0][1]
        
        if prob_bear > 0.7: return "BEAR"
        elif prob_bear < 0.6: return "BULL"
        else: return "NEUTRAL"

    def get_valid_picks(self, date, rank_df, ticker_list, top_n):
        if date not in rank_df.index: return []
        daily_ranks = rank_df.loc[date]
        candidates = daily_ranks[daily_ranks.index.isin(ticker_list)]
        candidates = candidates.dropna().sort_values()
        return candidates.head(top_n).index.tolist()

    def run_simulation(self):
        portfolio_value = [self.initial_balance]
        dates = [self.returns.index[0]]
        current_holdings = {} 
        current_regime = "NEUTRAL"
        last_rebalance_month = -1
        rebalance_count = 0
        bull_snapshot = None
        bear_snapshot = None
        
        print("Running Simulation... (Synchronized Monthly Rebalancing)")
        
        for i in range(1, len(self.returns)):
            date = self.returns.index[i]
            prev_date = self.returns.index[i-1]
            is_new_month = date.month != last_rebalance_month
            
            if is_new_month:
                rebalance_count += 1
                new_regime = self.get_regime(prev_date) 
                if new_regime != "NEUTRAL": current_regime = new_regime
                
                target_weights = {}
                if current_regime == "BULL":
                    target_weights[config.CRYPTO_TICKERS[0]] = 0.15
                    target_weights[config.hedge_instrument[0]] = 0.05
                    
                    picks_large = self.get_valid_picks(prev_date, self.screener_ranks, config.nifty50_tickers, 7)
                    picks_mid = self.get_valid_picks(prev_date, self.screener_ranks, config.nifty_mid_caps_30, 5)
                    picks_small = self.get_valid_picks(prev_date, self.screener_ranks, config.nifty_small_caps_20, 3)
                    
                    if picks_large: 
                        for p in picks_large: target_weights[p] = 0.40 / len(picks_large)
                    if picks_mid:
                        for p in picks_mid: target_weights[p] = 0.24 / len(picks_mid)
                    if picks_small:
                        for p in picks_small: target_weights[p] = 0.16 / len(picks_small)
                    bull_snapshot = (date, target_weights.copy())

                else: 
                    target_weights[config.hedge_instrument[0]] = 0.30 
                    target_weights[config.hedge_instrument[1]] = 0.20 
                    target_weights[config.CRYPTO_TICKERS[0]] = 0.10 
                    picks_safe = self.get_valid_picks(prev_date, self.defense_ranks, config.nifty50_tickers, 5)
                    if picks_safe:
                        for p in picks_safe: target_weights[p] = 0.40 / len(picks_safe)
                    else:
                        target_weights[config.hedge_instrument[1]] += 0.40
                    bear_snapshot = (date, target_weights.copy())
                
                current_holdings = target_weights
                last_rebalance_month = date.month

            daily_pnl = 0.0
            for ticker, weight in current_holdings.items():
                if ticker in self.returns.columns:
                    ret = self.returns.loc[date, ticker]
                    if pd.isna(ret): ret = 0.0
                    daily_pnl += weight * ret
            
            simple_daily_ret = np.exp(daily_pnl) - 1
            new_balance = portfolio_value[-1] * (1 + simple_daily_ret)
            portfolio_value.append(new_balance)
            dates.append(date)

        # --- SAVE REAL RESULTS ---
        portfolio_df = pd.Series(portfolio_value, index=dates, name="Strategy")
        nifty_ret = self.hmm_features['Nifty50_Ret'].cumsum()
        benchmark = self.initial_balance * np.exp(nifty_ret)
        benchmark = benchmark.reindex(dates).ffill()
        benchmark.name = "Benchmark"
        
        # Merge and Save
        results_df = pd.concat([portfolio_df, benchmark], axis=1)
        results_path = os.path.join(config.DATA_DIR, 'backtest_results.csv')
        results_df.to_csv(results_path)
        print(f"✅ Real Backtest Results saved to {results_path}")

        # Metrics
        years = (dates[-1] - dates[0]).days / 365.25
        cagr = (portfolio_df.iloc[-1] / portfolio_df.iloc[0]) ** (1/years) - 1
        roll_max = portfolio_df.cummax()
        max_dd = ((portfolio_df - roll_max) / roll_max).min() * 100

        print("\n" + "="*50)
        print(f"🚀 OPTIMIZED ALPHA ENGINE ({(years):.1f} Years)")
        print("="*50)
        print(f"{'Final Balance':<20} | ₹{portfolio_df.iloc[-1]:<14,.0f}")
        print(f"{'CAGR':<20} | {cagr*100:<14.2f}%")
        print(f"{'Rebalance Events':<20} | {rebalance_count:<14}")
        print(f"{'Max Drawdown':<20} | {max_dd:<14.2f}%")
        
        # Plot (Optional, dashboard will handle it)
        # plt.figure(figsize=(12, 6))
        # plt.plot(portfolio_df, label=f'Alpha Engine', color='purple')
        # plt.plot(benchmark, label='Nifty 50', color='gray', alpha=0.5)
        # plt.yscale('log')
        # plt.show()

if __name__ == "__main__":
    bt = TimeMachineBacktester()
    bt.run_simulation()