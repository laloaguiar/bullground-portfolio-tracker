"""
server.py — Flask server for BullGround Portfolio Tracker.
Routes, caching, pre-warm, browser auto-open.
Port: 5051
"""

import sys
import os
import threading
import time
import webbrowser
import copy
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from store import (
    load_portfolios, load_allocations, load_trades,
    add_rebalance, delete_rebalance, get_trades
)
from data import get_all_tickers, fetch_prices, refresh_cache, get_risk_free_rate
from portfolio import compute_portfolio_data, compute_compare_data

BASE_DIR = Path(__file__).parent
BRAND_DIR = BASE_DIR.parent.parent.parent / "brand" / "02-Branding"
CACHE_TTL = 300  # 5 minutes for computed data

app = Flask(__name__)

# ── In-memory cache ────────────────────────────────────────────────
_cache = {
    "portfolios": None,
    "allocations": None,
    "prices": None,
    "computed": {},  # {portfolio_id: {data, ts}}
    "compare": None,
    "compare_ts": 0.0,
    "prices_ts": 0.0,
}
_lock = threading.Lock()


def _load_base_data(force_refresh=False):
    """Load portfolios, allocations, and fetch prices."""
    with _lock:
        _cache["portfolios"] = load_portfolios()
        _cache["allocations"] = load_allocations()
        tickers = get_all_tickers(_cache["allocations"])
        print(f"  Fetching prices for {len(tickers)} tickers...")
        _cache["prices"] = fetch_prices(tickers, force_refresh=force_refresh)
        _cache["prices_ts"] = time.time()
        _cache["computed"] = {}  # Clear computed cache
        _cache["compare"] = None
        print(f"  ✓ Price data loaded for {len(_cache['prices'])} tickers")


def _get_portfolio(pid):
    """Get computed portfolio data with caching."""
    now = time.time()
    cached = _cache["computed"].get(pid)
    if cached and (now - cached["ts"]) < CACHE_TTL:
        return cached["data"]

    if not _cache["portfolios"]:
        _load_base_data()

    data = compute_portfolio_data(
        pid, _cache["allocations"], _cache["prices"], _cache["portfolios"]
    )
    _cache["computed"][pid] = {"data": data, "ts": now}
    return data


def _get_compare():
    """Get comparison data with caching."""
    now = time.time()
    if _cache["compare"] and (now - _cache["compare_ts"]) < CACHE_TTL:
        return _cache["compare"]

    if not _cache["portfolios"]:
        _load_base_data()

    data = compute_compare_data(
        _cache["allocations"], _cache["prices"], _cache["portfolios"]
    )
    _cache["compare"] = data
    _cache["compare_ts"] = now
    return data


# ── Routes ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "dashboard.html")


@app.route("/api/portfolios")
def api_portfolios():
    """List all portfolio definitions."""
    portfolios = _cache.get("portfolios") or load_portfolios()
    return jsonify(portfolios)


@app.route("/api/portfolio/<pid>")
def api_portfolio(pid):
    """Full data for one portfolio."""
    try:
        data = _get_portfolio(pid)
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/compare")
def api_compare():
    """Cross-portfolio comparison data."""
    try:
        data = _get_compare()
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/overlap")
def api_overlap():
    """Portfolio overlap matrix."""
    data = _get_compare()
    return jsonify(data.get("overlap", {}))


@app.route("/api/rebalance", methods=["POST"])
def api_add_rebalance():
    """Add a new rebalance."""
    try:
        body = request.json
        pid = body["portfolio_id"]
        date = body["date"]
        weights = body["weights"]
        note = body.get("note", "")

        # Convert weight values to float
        weights = {k: float(v) for k, v in weights.items()}

        trade_id = add_rebalance(pid, date, weights, note)

        # Invalidate caches
        with _lock:
            _cache["allocations"] = load_allocations()
            _cache["computed"] = {}
            _cache["compare"] = None

        return jsonify({"status": "ok", "trade_id": trade_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/rebalance/<trade_id>", methods=["DELETE"])
def api_delete_rebalance(trade_id):
    """Delete a rebalance."""
    try:
        deleted = delete_rebalance(trade_id)

        # Invalidate caches
        with _lock:
            _cache["allocations"] = load_allocations()
            _cache["computed"] = {}
            _cache["compare"] = None

        return jsonify({"status": "ok", "deleted": deleted})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/trades")
@app.route("/api/trades/<pid>")
def api_trades(pid=None):
    """Trade log, optionally filtered by portfolio."""
    trades = get_trades(pid)
    return jsonify({"trades": trades})


@app.route("/api/refresh", methods=["GET", "POST"])
def api_refresh():
    """Force refresh all data."""
    try:
        refresh_cache()
        _load_base_data(force_refresh=True)
        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/brand/<path:filename>")
def brand_assets(filename):
    return send_from_directory(BRAND_DIR, filename)


# ── Startup ────────────────────────────────────────────────────────

def _prewarm():
    time.sleep(0.3)
    print("\n🐂 BullGround Portfolio Tracker")
    print("  Loading data...")

    # Auto-migrate if no JSON data exists
    portfolios_path = BASE_DIR / "data" / "portfolios.json"
    if not portfolios_path.exists():
        print("  Running migration from Excel...")
        try:
            from migrate import run_migration
            run_migration()
        except Exception as e:
            print(f"  ⚠ Migration error: {e}")

    _load_base_data()

    # Pre-compute first portfolio
    try:
        _get_portfolio("conservador")
        print("  ✓ Pre-computed conservador data")
    except Exception as e:
        print(f"  ⚠ Pre-compute error: {e}")

    print(f"\n  ✅ Ready → http://localhost:5051\n")


def _open_browser():
    time.sleep(4)
    webbrowser.open("http://localhost:5051")


# Start prewarm regardless of how the app is launched (gunicorn or direct)
threading.Thread(target=_prewarm, daemon=True).start()

if __name__ == "__main__":
    threading.Thread(target=_open_browser, daemon=True).start()
    port = int(os.environ.get("PORT", 5051))
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
