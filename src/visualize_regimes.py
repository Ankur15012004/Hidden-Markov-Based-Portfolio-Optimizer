# src/visualize_regimes.py
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

def plot_regimes():
    # 1. Load Results
    results_path = os.path.join(config.PROCESSED_DATA_DIR, 'hmm_results.csv')
    if not os.path.exists(results_path):
        print("Run hmm_model.py first.")
        return

    df = pd.read_csv(results_path, parse_dates=['Date'], index_col='Date')
    
    # 2. Setup Plot
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Extract Nifty Prices (We need to reconstruct price from returns or fetch raw again)
    # Let's just fetch raw Nifty50 for plotting to be accurate
    raw_macro = pd.read_csv(os.path.join(config.RAW_DATA_DIR, 'macro_data.csv'), parse_dates=['Date'], index_col='Date')
    
    # Align dates (Intersection of HMM results and Raw Data)
    common_index = df.index.intersection(raw_macro.index)
    price_data = raw_macro.loc[common_index, 'Nifty50']
    regimes = df.loc[common_index, 'Regime']

    # 3. Create Colored Segments
    # We color the line segment t to t+1 based on the regime at t
    
    # Define Colors: 0=Green (Bull), 1=Red (Bear), 2=Black (Crash)
    # NOTE: Update these based on YOUR specific output. 
    # You said Regime 0 is Bull (+15%), Regime 1 is Bear (-11%)
    color_map = {0: 'green', 1: 'red', 2: 'black'}
    label_map = {0: 'Bull Market', 1: 'Bear/Correction', 2: 'Extreme/Anomaly'}

    print("Plotting Regimes...")
    
    for i in range(len(price_data) - 1):
        date_curr = price_data.index[i]
        date_next = price_data.index[i+1]
        
        val_curr = price_data.iloc[i]
        val_next = price_data.iloc[i+1]
        
        r = regimes.iloc[i]
        
        ax.plot([date_curr, date_next], [val_curr, val_next], 
                color=color_map.get(r, 'blue'), 
                linewidth=1.5)

    # 4. Formatting
    ax.set_title('Nifty 50 Detected Market Regimes (HMM)', fontsize=16)
    ax.set_ylabel('Nifty 50 Price')
    ax.grid(True, alpha=0.3)
    
    # Create Custom Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='green', lw=2, label='Bull (Regime 0)'),
        Line2D([0], [0], color='red', lw=2, label='Bear (Regime 1)'),
        Line2D([0], [0], color='black', lw=2, label='Crash (Regime 2)')
    ]
    ax.legend(handles=legend_elements, loc='upper left')

    # Save
    img_path = os.path.join(config.BASE_DIR, 'nifty_regimes_plot.png')
    plt.savefig(img_path)
    print(f"Plot saved to {img_path}")
    plt.show()

if __name__ == "__main__":
    plot_regimes()