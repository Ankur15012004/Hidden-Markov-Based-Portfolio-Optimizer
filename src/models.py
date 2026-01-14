# src/models.py
import pandas as pd
import numpy as np
import os
import sys
from hmmlearn.hmm import GaussianHMM
import joblib

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def train_hmm():
    print("--- Training Market Regime Model (HMM) ---")
    
    # 1. Load Features
    feature_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv')
    if not os.path.exists(feature_path):
        print("❌ Features not found. Run src.features first.")
        return

    df = pd.read_csv(feature_path, index_col=0, parse_dates=True)
    
    # 2. Load Scaler (Ensure we use the SAME scaler used during feature gen)
    scaler_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl')
    scaler = joblib.load(scaler_path)
    
    # 3. Prepare Data
    X = scaler.transform(df.values)
    
    # 4. Train HMM
    # n_components=2 (Bull/Bear)
    # covariance_type='full' allows for complex relationships
    model = GaussianHMM(n_components=2, covariance_type="full", n_iter=100, random_state=42)
    model.fit(X)
    
    # 5. Check "Bull" vs "Bear" Identification
    # HMM assigns State 0 and State 1 arbitrarily. We need to know which is which.
    # Usually, Bear market has HIGHER volatility.
    
    # Get the variance (diagonal of covariance matrix) for each state
    # Feature 1 is Volatility (index 1)
    volatility_state_0 = model.covars_[0][1][1]
    volatility_state_1 = model.covars_[1][1][1]
    
    print(f"   State 0 Vol Variance: {volatility_state_0:.4f}")
    print(f"   State 1 Vol Variance: {volatility_state_1:.4f}")
    
    # If State 0 is the high volatility one, we might want to swap logic or just remember it.
    # For now, our backtester assumes logic based on probability. 
    # Let's save the model and let the backtester interpret probabilities.
    
    # Save Model
    model_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl')
    joblib.dump(model, model_path)
    print(f"✅ HMM Model trained and saved to {model_path}")

if __name__ == "__main__":
    train_hmm()