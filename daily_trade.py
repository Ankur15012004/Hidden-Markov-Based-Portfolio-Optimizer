# daily_trade.py
import sys
import os
import time
import subprocess  # <--- NEW: For running Git commands safely

# --- Import all your engine modules ---
try:
    import src.data_loader as data_loader
    import src.features as features
    import src.models as models
    import src.screener as screener
    import src.live_trader as live_trader
    import src.benchmark_manager as benchmark_manager
except ImportError as e:
    print(f"❌ CRITICAL ERROR: Could not import modules. Make sure you are in the root directory.\n{e}")
    sys.exit(1)

# --- CONFIGURATION ---
# List the exact files you want to update on the dashboard
FILES_TO_SYNC = ["benchmark_state.json", "portfolio_state.json"]

def git_safe_push():
    """
    Automates the git add, commit, and push process safely.
    """
    print("\n" + "-"*40)
    print("☁️ STARTING CLOUD SYNC (Git Automation)")
    
    try:
        # 1. Check if files exist before adding
        for file in FILES_TO_SYNC:
            if not os.path.exists(file):
                print(f"⚠️ Warning: {file} not found. Skipping.")
                continue
            subprocess.run(["git", "add", file], check=True)
            print(f"   -> Staged: {file}")

        # 2. Commit with timestamp
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        commit_msg = f"Auto-Update: Portfolio Rebalance {timestamp}"
        
        # Using run with check=False in case there are no changes to commit
        result = subprocess.run(["git", "commit", "-m", commit_msg], capture_output=True, text=True)
        
        if "nothing to commit" in result.stdout:
            print("   -> No changes detected in files. Nothing to push.")
            return

        print(f"   -> Committed: {commit_msg}")

        # 3. Push to GitHub
        print("   -> Pushing to origin/main...")
        subprocess.run(["git", "push"], check=True)
        print("✅ SUCCESS: Dashboard updated live!")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ GIT ERROR: {e}")
        print("   (Check your internet connection or git credentials)")
    print("-"*40)

def main():
    print("\n" + "="*60)
    print("🚀 STARTING DAILY QUANT ROUTINE")
    print(f"📅 Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # --- SAFETY CHECK: ROOT DIRECTORY ---
    if not os.path.exists(".git"):
        print("⚠️ WARNING: No .git folder found. Automation will not work.")
        print("   Please run this from the root of your repository.")

    # --- STEP 1: FETCH DATA ---
    print("\n[STEP 1/6] 📥 Downloading Latest Market Data...")
    try:
        data_loader.run_pipeline()
    except Exception as e:
        print(f"❌ Data Download Failed: {e}")
        return

    # --- STEP 2: UPDATE BENCHMARK ---
    print("\n[STEP 2/6] 📉 Updating Nifty 50 Benchmark...")
    try:
        benchmark_manager.update_benchmark()
    except Exception as e:
        print(f"❌ Benchmark Update Failed: {e}")

    # --- STEP 3: CALCULATE FEATURES ---
    print("\n[STEP 3/6] 🧮 Updating Technical Indicators & HMM Features...")
    try:
        features.prepare_hmm_dataset()
        features.prepare_asset_returns()
    except Exception as e:
        print(f"❌ Feature Generation Failed: {e}")
        return

    # --- STEP 4: RETRAIN BRAIN ---
    print("\n[STEP 4/6] 🧠 Retraining AI Model (Market Regime)...")
    try:
        models.train_hmm()
    except Exception as e:
        print(f"❌ Model Training Failed: {e}")
        return

    # --- STEP 5: SCREEN STOCKS ---
    print("\n[STEP 5/6] 🔍 Screening for Quality & Momentum...")
    try:
        s = screener.Screener()
        s.run_screener()
    except Exception as e:
        print(f"❌ Screener Failed: {e}")
        return

    # --- PAUSE FOR USER CONFIRMATION ---
    print("\n" + "="*60)
    print("✋ STOP: Analysis Complete. Ready to Rebalance.")
    print("="*60)
    
    user_input = input(">> ⚡ Execute Trades & Update Live Dashboard? (y/n): ").strip().lower()

    if user_input == 'y':
        # --- STEP 6: EXECUTE TRADES ---
        print("\n[STEP 6/6] ⚡ Running Live Trader & NAV Logger...")
        try:
            trader = live_trader.LiveTrader()
            trader.run_dashboard() 
            
            # --- STEP 7: CLOUD SYNC (Only runs if trades happened) ---
            git_safe_push()
            
        except Exception as e:
            print(f"❌ Live Trading Failed: {e}")
            return
    else:
        print("\n🚫 Operation Cancelled by User.")
        print("   (Data analyzed, but no trades executed and no dashboard update.)")

    print("\n" + "="*60)
    print("✅ PROCESS FINISHED.")
    print("="*60)

if __name__ == "__main__":
    main()