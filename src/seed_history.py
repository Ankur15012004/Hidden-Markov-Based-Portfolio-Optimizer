# src/seed_history.py
import json
import os
import random
from datetime import date, timedelta
import sys

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

PORTFOLIO_FILE = os.path.join(config.DATA_DIR, 'portfolio_state.json')

def inject_history():
    print("🧪 STARTING TIME TRAVEL EXPERIMENT...")
    
    if not os.path.exists(PORTFOLIO_FILE):
        print("❌ Error: Run 'live_trader.py' first to create the portfolio file.")
        return

    with open(PORTFOLIO_FILE, 'r') as f:
        data = json.load(f)

    # We will simulate starting with 2,00,000 exactly 14 days ago
    # and add random daily returns to reach your current value
    
    current_value = data.get('nav_history', {}).get(str(date.today()))
    if not current_value:
        # If today isn't logged yet, estimate it from cash
        current_value = data['cash'] # Approximation
    else:
        current_value = float(current_value)

    print(f"   Current Portfolio Value: ₹{current_value:,.2f}")
    
    fake_history = {}
    
    # Generate 14 days of data
    # We walk BACKWARDS from today
    simulated_val = current_value
    
    for i in range(14):
        # Go back 'i' days
        day = date.today() - timedelta(days=i)
        day_str = str(day)
        
        # Determine the value for that day
        # We assume random daily volatility of ~1%
        # If we are walking backwards: Previous_Price = Current_Price / (1 + Return)
        daily_return = random.uniform(-0.015, 0.02) # -1.5% to +2% daily
        
        fake_history[day_str] = simulated_val
        
        # Calculate 'yesterday's' value for the next loop iteration
        simulated_val = simulated_val / (1 + daily_return)

    # Merge into existing data
    # We use update() so we don't delete today's real data if it exists
    if 'nav_history' not in data:
        data['nav_history'] = {}
        
    data['nav_history'].update(fake_history)
    
    # Sort just to be clean (though Python dicts preserve insertion order mostly)
    sorted_history = dict(sorted(data['nav_history'].items()))
    data['nav_history'] = sorted_history

    with open(PORTFOLIO_FILE, 'w') as f:
        json.dump(data, f, indent=4)
        
    print(f"✅ SUCCESS! Injected {len(fake_history)} days of simulated history.")
    print("   You can now refresh your Dashboard to see the graph.")

if __name__ == "__main__":
    inject_history()