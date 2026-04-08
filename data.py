"""
data.py — yfinance data fetching + local price cache for Portfolio Tracker.
Batch-downloads all tickers in one API call for speed.
"""

import json
import yfinance as yf
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).parent / "data"
import os as _os
CACHE_FILE = Path(_os.environ.get("PRICES_CACHE_PATH", DATA_DIR / "prices_cache.json"))


def get_all_tickers(allocations):
    """Extract unique set of all tickers across all portfolios + benchmarks + cash proxy."""
    tickers = set()
    for pid, alloc_list in allocations.items():
        for entry in alloc_list:
            for t in entry["weights"]:
                if t != "_cash":
                    tickers.add(t)
    # Add benchmarks
    tickers.update(["SPLV", "SPY", "QQQ"])
    # Add cash proxy
    tickers.add("JPST")
    # Add risk-free rate
    tickers.add("^IRX")
    return sorted(tickers)


def _load_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return {"last_updated": None, "tickers": {}}


def _save_cache(cache):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, default=str)


def fetch_prices(tickers, start_date="2020-12-29", force_refresh=False):
    """
    Fetch historical prices for all tickers. Uses cache + incremental updates.
    Returns dict: {ticker: {dates: [str], closes: [float]}}
    """
    cache = _load_cache()
    now = datetime.now()

    # Determine what needs fetching
    if force_refresh:
        tickers_to_fetch = list(tickers)
        fetch_start = start_date
    else:
        tickers_to_fetch = []
        fetch_start = start_date
        for t in tickers:
            if t not in cache["tickers"] or not cache["tickers"][t]["dates"]:
                tickers_to_fetch.append(t)
            else:
                last_date = cache["tickers"][t]["dates"][-1]
                last_dt = datetime.strptime(last_date, "%Y-%m-%d")
                if (now - last_dt).days > 1:
                    tickers_to_fetch.append(t)

    if tickers_to_fetch:
        print(f"  Fetching {len(tickers_to_fetch)} tickers from yfinance...")
        try:
            df = yf.download(
                tickers_to_fetch,
                start=start_date,
                auto_adjust=True,
                threads=True,
                progress=False
            )
            if df is not None and not df.empty:
                # Handle single ticker case
                if len(tickers_to_fetch) == 1:
                    ticker = tickers_to_fetch[0]
                    closes = df["Close"].dropna()
                    dates = [d.strftime("%Y-%m-%d") for d in closes.index]
                    values = [round(float(v), 4) for v in closes.values]
                    cache["tickers"][ticker] = {"dates": dates, "closes": values}
                else:
                    close_df = df["Close"] if "Close" in df.columns else df
                    for ticker in tickers_to_fetch:
                        if ticker in close_df.columns:
                            col = close_df[ticker].dropna()
                            dates = [d.strftime("%Y-%m-%d") for d in col.index]
                            values = [round(float(v), 4) for v in col.values]
                            cache["tickers"][ticker] = {"dates": dates, "closes": values}
                        else:
                            print(f"  ⚠ No data for {ticker}")
        except Exception as e:
            print(f"  ⚠ yfinance error: {e}")

    cache["last_updated"] = now.isoformat()
    _save_cache(cache)

    # Build result dict (only return requested tickers)
    result = {}
    for t in tickers:
        if t in cache["tickers"] and cache["tickers"][t]["dates"]:
            result[t] = cache["tickers"][t]
    return result


def get_price_on_date(prices, ticker, date_str):
    """Get the close price for a ticker on or before a specific date (forward-fill)."""
    if ticker not in prices or not prices[ticker]["dates"]:
        return None
    dates = prices[ticker]["dates"]
    closes = prices[ticker]["closes"]
    # Binary search for the date
    idx = None
    for i, d in enumerate(dates):
        if d <= date_str:
            idx = i
        else:
            break
    if idx is not None:
        return closes[idx]
    return closes[0] if closes else None


def get_prices_series(prices, ticker):
    """Return (dates_list, closes_list) for a ticker."""
    if ticker not in prices:
        return [], []
    return prices[ticker]["dates"], prices[ticker]["closes"]


def get_trading_dates(prices):
    """Get union of all trading dates across all tickers, sorted."""
    all_dates = set()
    for t, data in prices.items():
        all_dates.update(data["dates"])
    return sorted(all_dates)


def get_risk_free_rate(prices):
    """Get annualized risk-free rate from ^IRX (3-month T-bill)."""
    if "^IRX" in prices and prices["^IRX"]["closes"]:
        latest = prices["^IRX"]["closes"][-1]
        return latest / 100.0  # ^IRX is in percentage points
    return 0.045  # Fallback 4.5%


def refresh_cache():
    """Force clear and re-fetch everything."""
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
    return True
