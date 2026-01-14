# src/hmm_model.py
import pandas as pd
import numpy as np
import joblib  # To save the trained model
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class RegimeDetector:
    def __init__(self, n_components=3, covariance_type="full", n_iter=1000):
        """
        Initializes the HMM Model.
        n_components=3: Bull, Bear, Choppy
        covariance_type="full": Allows correlation between features (e.g., VIX up = Returns down)
        """
        self.model = GaussianHMM(
            n_components=n_components, 
            covariance_type=covariance_type, 
            n_iter=n_iter,
            random_state=42, # Fixed seed for reproducibility
            verbose=True
        )
        self.n_components = n_components
        self.scaler = StandardScaler() # To normalize data

    def fit(self, data):
        """
        Trains the model.
        IMPORTANT: Scales the data first!
        """
        print(f"Scaling data and training HMM with {self.n_components} regimes...")
        
        # 1. Scale the data (Mean=0, Var=1)
        self.scaler.fit(data)
        scaled_data = self.scaler.transform(data)
        
        # 2. Train HMM
        self.model.fit(scaled_data)
        
        if self.model.monitor_.converged:
            print("Model Converged successfully.")
        else:
            print("Warning: Model did not converge. Try increasing n_iter.")

    def predict(self, data):
        """
        Predicts the regime.
        """
        # Must scale input data using the SAME scaler before predicting
        scaled_data = self.scaler.transform(data)
        return self.model.predict(scaled_data)
    
    def save_model(self, filename_model="hmm_model.pkl", filename_scaler="hmm_scaler.pkl"):
        """
        Saves both the HMM model AND the Scaler.
        We need the scaler later to transform new live data.
        """
        path_model = os.path.join(config.PROCESSED_DATA_DIR, filename_model)
        path_scaler = os.path.join(config.PROCESSED_DATA_DIR, filename_scaler)
        
        joblib.dump(self.model, path_model)
        joblib.dump(self.scaler, path_scaler)
        print(f"Model saved to {path_model}")
        print(f"Scaler saved to {path_scaler}")

def train_and_visualize():
    # 1. Load Data
    data_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv')
    if not os.path.exists(data_path):
        print("Error: Features not found. Run src/features.py first.")
        return

    df = pd.read_csv(data_path, parse_dates=['Date'], index_col='Date')
    
    # 2. Train
    # Using all columns as features
    X_train = df.values
    
    detector = RegimeDetector(n_components=3)
    detector.fit(X_train)
    
    # 3. Get Regimes
    regimes = detector.predict(X_train)
    df['Regime'] = regimes
    
    # 4. Save Results with Regimes
    results_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_results.csv')
    df.to_csv(results_path)
    detector.save_model()
    
    # 5. ANALYSIS: Map Numbers to Meanings
    # This is crucial. HMM assigns 0, 1, 2 randomly. We need to know which is which.
    print("\n" + "="*40)
    print("REGIME ANALYSIS (Decode this map!)")
    print("="*40)
    
    regime_stats = pd.DataFrame()
    
    for i in range(detector.n_components):
        subset = df[df['Regime'] == i]
        count = len(subset)
        
        # Annualized metrics for context
        avg_ret = subset['Nifty50_Ret'].mean() * 252 * 100 
        avg_vol = subset['Nifty_Vol_21d'].mean() * np.sqrt(252) * 100 
        
        print(f"Regime {i}:")
        print(f"  - Count: {count} days")
        print(f"  - Avg Annual Return: {avg_ret:.2f}%")
        print(f"  - Avg Annual Volatility: {avg_vol:.2f}%")
        
        # Store for heuristic logic
        regime_stats.loc[i, 'Return'] = avg_ret
        regime_stats.loc[i, 'Volatility'] = avg_vol

    print("="*40)
    
    # Heuristic Naming (Automated attempt)
    # Bear = Lowest Return
    # Bull = Highest Return (usually) or Low Vol + High Ret
    bear_regime = regime_stats['Return'].idxmin()
    bull_regime = regime_stats['Return'].idxmax()
    print(f"Automated Guess -> Bull Market: Regime {bull_regime}")
    print(f"Automated Guess -> Bear Market: Regime {bear_regime}")

if __name__ == "__main__":
    train_and_visualize()