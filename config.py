# config.py
import os

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Create directories if they don't exist
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

# --- DATES ---
START_DATE = "2015-01-01"  # Enough history for HMM training
END_DATE = None            # None means "Today"

# --- ASSETS ---
# 1. MACRO INDICATORS
MACRO_TICKERS = {
    "^NSEI": "Nifty50",       # Market Proxy
    "^INDIAVIX": "IndiaVIX",  # Volatility
    "USDINR=X": "USD_INR",       # Currency
    "CL=F": "Crude_Oil",      # Brent/WTI Crude
    "GC=F": "Gold_Futures"    # Global Gold Sentiment
}

# 2. TRADEABLE ASSETS

nifty50_tickers = [
    "TITAN.NS", "HINDALCO.NS", "NESTLEIND.NS", "NTPC.NS", "BAJFINANCE.NS", 
    "ONGC.NS", "BRITANNIA.NS", "COALINDIA.NS", "ITC.NS", "TCS.NS", 
    "JSWSTEEL.NS", "POWERGRID.NS", "SUNPHARMA.NS", "INFY.NS", "HDFCLIFE.NS", 
    "DIVISLAB.NS", "SBIN.NS", "LT.NS", "BPCL.NS", "ADANIPORTS.NS", 
    "ULTRACEMCO.NS", "BAJAJFINSV.NS", "M&M.NS", "HCLTECH.NS", "HDFCBANK.NS", 
    "ASIANPAINT.NS", "KOTAKBANK.NS", "ICICIBANK.NS", "RELIANCE.NS", "DRREDDY.NS", 
    "AXISBANK.NS", "WIPRO.NS", "TMCV.NS", "HEROMOTOCO.NS", "APOLLOHOSP.NS", 
    "CIPLA.NS", "TATASTEEL.NS", "EICHERMOT.NS", "MARUTI.NS", "SBILIFE.NS", 
    "HINDUNILVR.NS", "TECHM.NS", "BHARTIARTL.NS", "GRASIM.NS", "ADANIENT.NS", 
    "UPL.NS", "TATACONSUM.NS", "BAJAJ-AUTO.NS"
]

# --- CLEANED LIST (Risky names removed) ---
nifty_mid_caps_30 = [
    'BSE.NS',
    'DIXON.NS',
    'HEROMOTOCO.NS',
    'SWIGGY.NS',          # Will be ignored by screener until data matures
    'WAAREEENER.NS',      # Will be ignored by screener until data matures
    'FORTIS.NS',
    'INDUSINDBK.NS',
    'NATIONALUM.NS',
    'COFORGE.NS',
    'POLICYBZR.NS',
    'SAIL.NS',
    'POWERINDIA.NS',
    'INDUSTOWER.NS',
    'BHEL.NS',
    'PERSISTENT.NS',
    'HDFCAMC.NS',
    'ASHOKLEY.NS',
    'FEDERALBNK.NS',
    'IDFCFIRSTB.NS',
    'AUBANK.NS',
    'RVNL.NS',
    'LTF.NS',
    'CUMMINSIND.NS',
    'LUPIN.NS',
    'BDL.NS',
    'GMRAIRPORT.NS'
]

nifty_small_caps_20 = [
    'RBLBANK.NS',
    'KARURVYSYA.NS',
    'FORCEMOT.NS',
    'POONAWALLA.NS',
    'IIFL.NS',
    'PNBHOUSING.NS',
    'MANAPPURAM.NS',
    'CUB.NS',
    'JKTYRE.NS',
    'NBCC.NS',
    'WELCORP.NS',
    'LAURUSLABS.NS',
    'CHENNPETRO.NS',
    'BANDHANBNK.NS',
    'DEEPAKFERT.NS',
    'CEATLTD.NS',
    'GPIL.NS',
    'GESHIP.NS',
    'LEMONTREE.NS',
    'ECLERX.NS'
]

hedge_instrument = ["GOLDBEES.NS", "LIQUIDBEES.NS"]

# 3. CRYPTO
CRYPTO_TICKERS = ["BTC-INR"]

print("Configuration Loaded. Paths set.")