# src/dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import sys
import joblib
import yfinance as yf
from datetime import date, datetime, timedelta

# Add root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Alpha Engine | Institutional Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .stApp { background-color: #000000; }
    .metric-card { background-color: #111111; border: 1px solid #333333; padding: 15px; border-radius: 4px; text-align: center; }
    .regime-banner { padding: 12px; border-radius: 4px; text-align: center; font-weight: 600; font-size: 16px; margin-bottom: 20px; letter-spacing: 1px; color: white; text-transform: uppercase; }
    div[data-testid="stDataFrame"] { width: 100%; }
</style>
""", unsafe_allow_html=True)

# --- HELPER FUNCTIONS ---
def load_live_portfolio():
    path = os.path.join(config.DATA_DIR, 'portfolio_state.json')
    if os.path.exists(path):
        try:
            with open(path, 'r') as f: return json.load(f)
        except: return None
    return None

def load_backtest_data():
    results_path = os.path.join(config.DATA_DIR, 'backtest_results.csv')
    if not os.path.exists(results_path): return pd.DataFrame()
    return pd.read_csv(results_path, index_col=0, parse_dates=True)

def load_ai_models():
    try:
        model = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_model.pkl'))
        scaler = joblib.load(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_scaler.pkl'))
        features = pd.read_csv(os.path.join(config.PROCESSED_DATA_DIR, 'hmm_features.csv'), index_col=0, parse_dates=True)
        return model, scaler, features
    except:
        return None, None, None

def get_current_regime():
    model, scaler, features = load_ai_models()
    if model:
        try:
            last_row = features.iloc[[-1]]
            scaled = scaler.transform(last_row)
            prob_bear = model.predict_proba(scaled)[0][1]
            if prob_bear > 0.7: return "BEAR", prob_bear
            elif prob_bear < 0.6: return "BULL", prob_bear
            else: return "NEUTRAL", prob_bear
        except: return "UNKNOWN", 0.5
    return "UNKNOWN", 0.5

@st.cache_data(ttl=3600)
def get_live_benchmark_data(start_date, end_date):
    try:
        safe_start = pd.to_datetime(start_date) - timedelta(days=7)
        safe_end = pd.to_datetime(end_date) + timedelta(days=1)
        
        df = yf.download("^NSEI", start=safe_start, end=safe_end, progress=False)
        if df.empty: return pd.DataFrame()
        
        if isinstance(df.columns, pd.MultiIndex): df = df['Close']
        elif 'Close' in df.columns: df = df['Close']
        else: return pd.DataFrame()

        df = df[df.index >= pd.to_datetime(start_date)]
        full_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df = df.reindex(full_range).ffill()
        return df
    except: return pd.DataFrame()

# --- LOAD STATE ---
portfolio = load_live_portfolio()
regime, prob_bear = get_current_regime()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ALPHA ENGINE")
    st.markdown("---")
    if portfolio:
        st.success("SYSTEM ONLINE")
        st.metric("LIQUID CASH", f"₹{portfolio['cash']:,.0f}")
    else:
        st.error("SYSTEM OFFLINE")
    st.markdown("---")
    st.markdown("**STRATEGY PROFILE**")
    st.caption("Multifactor Quality-Momentum")
    st.caption("Regime Switching (HMM)")

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["LIVE DASHBOARD", "HISTORICAL BACKTEST", "LIVE RISK ANALYTICS"])

# ==========================================
# TAB 1: LIVE COMMAND CENTER
# ==========================================
with tab1:
    if regime == "BULL":
        st.markdown(f'<div class="regime-banner" style="background-color: #006400;">MARKET REGIME: BULL (RISK ON) | BEAR PROB: {prob_bear:.1%}</div>', unsafe_allow_html=True)
    elif regime == "BEAR":
        st.markdown(f'<div class="regime-banner" style="background-color: #8B0000;">MARKET REGIME: BEAR (RISK OFF) | BEAR PROB: {prob_bear:.1%}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="regime-banner" style="background-color: #B8860B;">MARKET REGIME: NEUTRAL | BEAR PROB: {prob_bear:.1%}</div>', unsafe_allow_html=True)

    if portfolio:
        cash = portfolio['cash']
        holdings_data = []
        equity_val = 0; crypto_val = 0; gold_val = 0
        
        for t, d in portfolio['holdings'].items():
            val = d['qty'] * d['avg_price']
            asset_type = "Equity"
            if t in config.CRYPTO_TICKERS: 
                asset_type = "Crypto"; crypto_val += val
            elif t in config.hedge_instrument: 
                asset_type = "Fixed Income"; gold_val += val
            else: equity_val += val
                
            holdings_data.append({
                "Ticker": t, "Class": asset_type, "Qty": d['qty'],
                "Avg Price": d['avg_price'], "Mkt Value": val, "Alloc": 0
            })

        total_aum = cash + equity_val + crypto_val + gold_val
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TOTAL AUM", f"₹{total_aum:,.0f}")
        c2.metric("EQUITY EXP.", f"{(equity_val/total_aum)*100:.1f}%")
        c3.metric("CRYPTO EXP.", f"{(crypto_val/total_aum)*100:.1f}%")
        c4.metric("HEDGE/CASH", f"{((gold_val+cash)/total_aum)*100:.1f}%")
        
        st.markdown("---")

        # LIVE PERFORMANCE CHART
        st.subheader("LIVE PERFORMANCE VS BENCHMARK")
        nav_history = portfolio.get('nav_history', {})
        if nav_history:
            df_nav = pd.DataFrame(list(nav_history.items()), columns=['Date', 'Fund Value'])
            df_nav['Date'] = pd.to_datetime(df_nav['Date'])
            df_nav.set_index('Date', inplace=True)
            df_nav.sort_index(inplace=True)
            
            if not df_nav.empty:
                start_date = df_nav.index[0]
                
                # --- FORCE VISIBILITY FOR SINGLE DOT ---
                if len(df_nav) == 1:
                    # Create a 2-day window around the single date
                    range_x = [start_date - timedelta(days=1), start_date + timedelta(days=1)]
                else:
                    range_x = None

                bench_df = get_live_benchmark_data(start_date, df_nav.index[-1])
                
                fig = go.Figure()
                
                # Plot Fund (Neon Green, Big Marker)
                fig.add_trace(go.Scatter(
                    x=df_nav.index, y=df_nav['Fund Value'], 
                    mode='lines+markers', 
                    name='Alpha Fund', 
                    line=dict(color='#00FF00', width=2),
                    marker=dict(color='#00FF00', size=14, line=dict(color='white', width=2))
                ))
                
                if not bench_df.empty:
                    bench_norm = (bench_df / bench_df.iloc[0]) * df_nav['Fund Value'].iloc[0]
                    fig.add_trace(go.Scatter(x=bench_norm.index, y=bench_norm, mode='lines', name='Benchmark', line=dict(color='#888888', width=1, dash='dash')))
                
                fig.update_layout(
                    template="plotly_dark", 
                    height=400, 
                    margin=dict(l=0, r=0, t=20, b=0),
                    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
                    xaxis_range=range_x # Force the range
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Waiting for data...")
        else:
            st.info("Awaiting NAV History Data...")

        c_table, c_pie = st.columns([2, 1])
        with c_table:
            st.subheader("POSITIONS")
            if holdings_data:
                df_h = pd.DataFrame(holdings_data)
                df_h['Alloc'] = (df_h['Mkt Value'] / total_aum) * 100
                st.dataframe(df_h.style.format({"Avg Price": "{:.2f}", "Mkt Value": "{:.2f}", "Alloc": "{:.1f}%", "Qty": "{:.4f}"}), use_container_width=True)
        with c_pie:
            st.subheader("ALLOCATION")
            if total_aum > 0:
                alloc_df = pd.DataFrame([["Cash", cash], ["Equity", equity_val], ["Crypto", crypto_val], ["Hedge", gold_val]], columns=['Asset', 'Value'])
                alloc_df = alloc_df[alloc_df['Value'] > 0]
                fig_p = px.pie(alloc_df, values='Value', names='Asset', hole=0.6, color_discrete_sequence=["#444", "#00FF00", "#FFA500", "#FFD700"])
                fig_p.update_layout(template="plotly_dark", showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
                st.plotly_chart(fig_p, use_container_width=True)
    else:
        st.warning("Initialize Live Trader to View Dashboard.")

# ==========================================
# TAB 2: HISTORICAL BACKTEST
# ==========================================
with tab2:
    st.subheader("HISTORICAL SIMULATION (10-YEAR)")
    df_hist = load_backtest_data()
    
    if not df_hist.empty:
        c1, c2, c3 = st.columns(3)
        start_v = df_hist['Strategy'].iloc[0]
        end_v = df_hist['Strategy'].iloc[-1]
        years = (df_hist.index[-1] - df_hist.index[0]).days / 365.25
        cagr = (end_v / start_v) ** (1/years) - 1
        
        c1.metric("CAGR", f"{cagr*100:.2f}%")
        c2.metric("TOTAL RETURN", f"{(end_v/start_v - 1)*100:,.0f}%")
        c3.metric("ALPHA", f"{(end_v - df_hist['Benchmark'].iloc[-1]):,.0f}")
        
        fig = px.line(df_hist, x=df_hist.index, y=['Strategy', 'Benchmark'], color_discrete_map={"Strategy": "#00FF00", "Benchmark": "#666"})
        fig.update_layout(template="plotly_dark", height=500, xaxis_title="", yaxis_title="Wealth Index")
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 3: LIVE RISK & ANALYTICS
# ==========================================
with tab3:
    st.subheader("LIVE FUND DIAGNOSTICS")
    if portfolio:
        nav_history = portfolio.get('nav_history', {})
        
        # We need at least 1 point to plot Benchmark, even if Fund is flat
        if len(nav_history) >= 1:
            df_live = pd.DataFrame(list(nav_history.items()), columns=['Date', 'Value'])
            df_live['Date'] = pd.to_datetime(df_live['Date'])
            df_live.set_index('Date', inplace=True)
            df_live.sort_index(inplace=True)
            
            # Fetch Benchmark for same period
            bench_df = get_live_benchmark_data(df_live.index[0], df_live.index[-1])
            
            # Calculate Returns
            daily_ret = df_live['Value'].pct_change().fillna(0) # Fill NaN for Day 1
            bench_ret = bench_df.pct_change().fillna(0) if not bench_df.empty else pd.Series()
            
            # Drawdown
            roll_max = df_live['Value'].cummax()
            drawdown = (df_live['Value'] - roll_max) / roll_max
            
            view_mode = st.selectbox("SELECT METRIC", ["Drawdown (Underwater)", "Daily Returns"])
            
            if view_mode == "Drawdown (Underwater)":
                fig_dd = go.Figure()
                fig_dd.add_trace(go.Scatter(x=drawdown.index, y=drawdown, fill='tozeroy', name='Fund DD', line=dict(color='#FF4444')))
                fig_dd.update_layout(template="plotly_dark", height=400, yaxis_tickformat=".2%")