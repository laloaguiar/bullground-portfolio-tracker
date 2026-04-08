"""
store.py — JSON persistence layer for BullGround Portfolio Tracker.
Reads/writes portfolios, allocations, and trades from data/ directory.
"""

import json
import uuid
import os
from pathlib import Path
from datetime import datetime

DATA_DIR = Path(__file__).parent / "data"


def _ensure_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load(filename, default=None):
    path = DATA_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default if default is not None else {}


def _save(filename, data):
    _ensure_dir()
    path = DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


# ── Portfolio definitions ──────────────────────────────────────────

def load_portfolios():
    return _load("portfolios.json", {})


def save_portfolios(data):
    _save("portfolios.json", data)


# ── Allocations (weight history) ───────────────────────────────────

def load_allocations():
    return _load("allocations.json", {})


def save_allocations(data):
    _save("allocations.json", data)


def get_portfolio_state(portfolio_id, as_of_date=None):
    """Return the active allocation weights for a portfolio at a given date."""
    allocs = load_allocations().get(portfolio_id, [])
    if not allocs:
        return {}
    if as_of_date is None:
        return allocs[-1]["weights"]
    # Find the last allocation on or before as_of_date
    active = allocs[0]["weights"]
    for entry in allocs:
        if entry["date"] <= as_of_date:
            active = entry["weights"]
        else:
            break
    return active


# ── Trades / rebalance log ─────────────────────────────────────────

def load_trades():
    return _load("trades.json", {"trades": []})


def save_trades(data):
    _save("trades.json", data)


def add_rebalance(portfolio_id, date, new_weights, note=""):
    """
    Add a rebalance event.
    1. Validate weights sum to ~1.0
    2. Append to allocations
    3. Log in trades
    Returns trade_id.
    """
    total = sum(new_weights.values())
    if abs(total - 1.0) > 0.015:
        raise ValueError(f"Weights sum to {total:.4f}, must be ~1.0")
    # Normalize to exactly 1.0
    if abs(total - 1.0) > 0.0001:
        factor = 1.0 / total
        new_weights = {k: round(v * factor, 6) for k, v in new_weights.items()}

    # Get current weights (before rebalance)
    weights_before = get_portfolio_state(portfolio_id, date)

    # Update allocations
    allocs = load_allocations()
    if portfolio_id not in allocs:
        allocs[portfolio_id] = []

    # Remove any existing allocation on the same date
    allocs[portfolio_id] = [a for a in allocs[portfolio_id] if a["date"] != date]
    allocs[portfolio_id].append({"date": date, "weights": new_weights})
    allocs[portfolio_id].sort(key=lambda x: x["date"])
    save_allocations(allocs)

    # Log trade
    trade_id = str(uuid.uuid4())[:8]
    trades = load_trades()
    trades["trades"].append({
        "id": trade_id,
        "portfolio": portfolio_id,
        "date": date,
        "type": "rebalance",
        "weights_before": weights_before,
        "weights_after": new_weights,
        "note": note,
        "created_at": datetime.now().isoformat()
    })
    trades["trades"].sort(key=lambda x: x["date"])
    save_trades(trades)
    return trade_id


def delete_rebalance(trade_id):
    """Remove a rebalance from both allocations and trades."""
    trades = load_trades()
    target = None
    for t in trades["trades"]:
        if t["id"] == trade_id:
            target = t
            break
    if not target:
        raise ValueError(f"Trade {trade_id} not found")

    # Remove from trades
    trades["trades"] = [t for t in trades["trades"] if t["id"] != trade_id]
    save_trades(trades)

    # Remove from allocations
    allocs = load_allocations()
    pid = target["portfolio"]
    date = target["date"]
    if pid in allocs:
        allocs[pid] = [a for a in allocs[pid] if a["date"] != date]
        save_allocations(allocs)

    return target


def get_trades(portfolio_id=None):
    """Get trade log, optionally filtered by portfolio."""
    trades = load_trades()
    if portfolio_id:
        return [t for t in trades["trades"] if t["portfolio"] == portfolio_id]
    return trades["trades"]
