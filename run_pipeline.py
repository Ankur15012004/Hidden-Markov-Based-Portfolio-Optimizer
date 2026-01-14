# run_pipeline.py
import sys
import os

# --- Import your modules ---
try:
    import src.data_loader as data_loader
    import src.features as features
    import src.models as models       # <--- NEW IMPORT
    import src.screener as screener
    import src.backtest_final as backtest
except ImportError as e:
    print(f"[CRITICAL ERROR] Could not import modules: {e}")
    sys.exit(1)

def main():
    print("="*60)
    print("🚀 STARTING WALL STREET ROCKET SCIENTIST PIPELINE")
    print("="*60)

    # --- STAGE 1: DATA ---
    print("\n[STAGE 1/5] Downloading & Cleaning Data...")
    try:
        data_loader.run_pipeline()
    except Exception as e:
        print(f"❌ Stage 1 Failed: {e}")
        return

    # --- STAGE 2: FEATURES ---
    print("\n[STAGE 2/5] Calculating Returns & HMM Features...")
    try:
        features.prepare_hmm_dataset()
        features.prepare_asset_returns()
    except Exception as e:
        print(f"❌ Stage 2 Failed: {e}")
        return

    # --- STAGE 3: TRAINING (NEW) ---
    print("\n[STAGE 3/5] Training AI Brain (HMM)...")
    try:
        models.train_hmm()
    except Exception as e:
        print(f"❌ Stage 3 Failed: {e}")
        return

    # --- STAGE 4: SCREENER ---
    print("\n[STAGE 4/5] Running Quality-Momentum Screener...")
    try:
        s = screener.Screener()
        s.run_screener()
    except Exception as e:
        print(f"❌ Stage 4 Failed: {e}")
        return

    # --- STAGE 5: BACKTEST ---
    print("\n[STAGE 5/5] Running Final Simulation (The Truth)...")
    try:
        bt = backtest.TimeMachineBacktester()
        bt.run_simulation()
    except Exception as e:
        print(f"❌ Stage 5 Failed: {e}")
        # Print full trace for debugging
        import traceback
        traceback.print_exc() 
        return

    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE. READY FOR DEPLOYMENT.")
    print("="*60)

if __name__ == "__main__":
    main()