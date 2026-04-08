"""
portfolio.py — NAV calculation engine for BullGround Portfolio Tracker.
Computes daily NAV series from allocation weights × live prices.
Handles rebalances, cash proxy returns, and benchmark tracking.
"""

import numpy as np
from datetime import datetime

from store import load_portfolios, load_allocations, get_portfolio_state
from data import get_price_on_date, get_prices_series, get_trading_dates, get_risk_free_rate
from metrics import (
    compute_all_metrics, daily_returns, monthly_returns, drawdown_series,
    rolling_sharpe, rolling_beta, position_attribution, portfolio_overlap
)


def calculate_nav_series(portfolio_id, allocations, prices, portfolios):
    """
    Calculate daily NAV series for a portfolio from inception to latest date.

    Algorithm:
    1. Start at inception date with NAV = 100.00
    2. Allocate: shares_i = (100 * weight_i) / price_i at inception
    3. Cash earns daily return of JPST proxy
    4. Each day: NAV = sum(shares_i * price_i) + cash_value
    5. On rebalance dates: sell all, re-allocate at new weights based on current NAV
    6. Between rebalances, weights drift naturally

    Returns: (dates_list, nav_list, bench_list)
    """
    portfolio_def = portfolios.get(portfolio_id, {})
    benchmark = portfolio_def.get("benchmark", "SPY")
    inception = portfolio_def.get("inception", "2020-12-31")
    cash_proxy = portfolio_def.get("cash_proxy", "JPST")

    alloc_list = allocations.get(portfolio_id, [])
    if not alloc_list:
        return [], [], []

    # Get all trading dates from inception onward
    all_dates = get_trading_dates(prices)
    dates = [d for d in all_dates if d >= inception]
    if not dates:
        return [], [], []

    # Build rebalance date lookup
    rebalance_dates = {a["date"]: a["weights"] for a in alloc_list}

    # Cash proxy daily returns
    cash_dates, cash_closes = get_prices_series(prices, cash_proxy)
    cash_daily = {}
    if len(cash_closes) >= 2:
        for i in range(1, len(cash_dates)):
            if cash_closes[i - 1] > 0:
                cash_daily[cash_dates[i]] = cash_closes[i] / cash_closes[i - 1] - 1
    fallback_cash_daily = (1 + 0.045) ** (1 / 252) - 1  # 4.5% annual

    # Initialize
    nav = 100.0
    shares = {}  # {ticker: num_shares}
    cash_value = 0.0

    # Find the first allocation that applies
    first_alloc = alloc_list[0]
    initial_weights = first_alloc["weights"]

    # Allocate initial positions
    for ticker, weight in initial_weights.items():
        if ticker == "_cash":
            cash_value = nav * weight
        else:
            p = get_price_on_date(prices, ticker, dates[0])
            if p and p > 0:
                shares[ticker] = (nav * weight) / p
            else:
                # Can't buy this ticker, add to cash
                cash_value += nav * weight

    # Track benchmark
    bench_start = get_price_on_date(prices, benchmark, dates[0])
    if not bench_start or bench_start <= 0:
        bench_start = 100.0
    bench_shares = 100.0 / bench_start

    nav_series = [100.0]
    bench_series = [100.0]
    nav_dates = [dates[0]]

    for i in range(1, len(dates)):
        d = dates[i]

        # Check for rebalance
        is_rebalance = d in rebalance_dates

        # Calculate current NAV
        current_nav = 0.0
        for ticker, num_shares in shares.items():
            p = get_price_on_date(prices, ticker, d)
            if p:
                current_nav += num_shares * p

        # Cash with daily return
        cash_ret = cash_daily.get(d, fallback_cash_daily)
        cash_value *= (1 + cash_ret)
        current_nav += cash_value

        if current_nav <= 0:
            current_nav = nav_series[-1]  # Preserve last known NAV

        if is_rebalance:
            # Re-allocate at new weights
            new_weights = rebalance_dates[d]
            shares = {}
            cash_value = 0.0
            for ticker, weight in new_weights.items():
                if ticker == "_cash":
                    cash_value = current_nav * weight
                else:
                    p = get_price_on_date(prices, ticker, d)
                    if p and p > 0:
                        shares[ticker] = (current_nav * weight) / p
                    else:
                        cash_value += current_nav * weight

        # Benchmark NAV
        bench_p = get_price_on_date(prices, benchmark, d)
        bench_nav = bench_shares * bench_p if bench_p else bench_series[-1]

        nav_series.append(round(current_nav, 4))
        bench_series.append(round(bench_nav, 4))
        nav_dates.append(d)

    return nav_dates, nav_series, bench_series


def get_current_weights(portfolio_id, allocations, prices):
    """Get the current (drifted) weights based on latest prices."""
    alloc_list = allocations.get(portfolio_id, [])
    if not alloc_list:
        return {}

    latest_alloc = alloc_list[-1]["weights"]
    all_dates = get_trading_dates(prices)
    if not all_dates:
        return latest_alloc

    latest_date = all_dates[-1]
    rebal_date = alloc_list[-1]["date"]

    # Calculate current market value per position
    total = 0.0
    position_values = {}
    for ticker, weight in latest_alloc.items():
        if ticker == "_cash":
            position_values["_cash"] = weight * 100  # Approximate
            total += weight * 100
        else:
            p_rebal = get_price_on_date(prices, ticker, rebal_date)
            p_now = get_price_on_date(prices, ticker, latest_date)
            if p_rebal and p_now and p_rebal > 0:
                value = weight * 100 * (p_now / p_rebal)
                position_values[ticker] = value
                total += value

    if total <= 0:
        return latest_alloc

    return {t: round(v / total, 4) for t, v in position_values.items()}


def compute_portfolio_data(portfolio_id, allocations, prices, portfolios):
    """
    Compute everything for a single portfolio: NAV, metrics, charts data.
    Returns the full response dict for /api/portfolio/<id>.
    """
    portfolio_def = portfolios.get(portfolio_id, {})

    # NAV series
    nav_dates, nav_series, bench_series = calculate_nav_series(
        portfolio_id, allocations, prices, portfolios
    )
    if not nav_series:
        return {"id": portfolio_id, "error": "No data available"}

    # Risk-free rate
    rf = get_risk_free_rate(prices)

    # Monthly returns
    monthly_port = monthly_returns(nav_series, nav_dates)
    monthly_bench = monthly_returns(bench_series, nav_dates)

    # All metrics
    metrics = compute_all_metrics(
        nav_series, bench_series, nav_dates,
        monthly_port, monthly_bench, rf
    )

    # Drawdown series
    dd_series = drawdown_series(nav_series)

    # Rolling metrics
    d_rets = daily_returns(nav_series)
    b_rets = daily_returns(bench_series)
    r_sharpe = rolling_sharpe(d_rets, nav_dates, rf)
    r_beta = rolling_beta(d_rets, b_rets, nav_dates)

    # Current weights (drifted)
    current_weights = get_current_weights(portfolio_id, allocations, prices)

    # Position attribution (from last rebalance to now)
    alloc_list = allocations.get(portfolio_id, [])
    last_alloc = alloc_list[-1] if alloc_list else None
    attribution = {"top_contributors": [], "top_detractors": []}
    if last_alloc:
        rebal_date = last_alloc["date"]
        latest_date = nav_dates[-1] if nav_dates else None
        if latest_date:
            prices_start = {}
            prices_end = {}
            for t in last_alloc["weights"]:
                if t != "_cash":
                    ps = get_price_on_date(prices, t, rebal_date)
                    pe = get_price_on_date(prices, t, latest_date)
                    if ps:
                        prices_start[t] = ps
                    if pe:
                        prices_end[t] = pe
            attrib = position_attribution(
                last_alloc["weights"], prices_start, prices_end,
                list(last_alloc["weights"].keys())
            )
            if attrib:
                attribution["top_contributors"] = attrib[:5]
                attribution["top_detractors"] = list(reversed(attrib[-5:])) if len(attrib) > 5 else []

    # Excess return series
    excess_series = []
    for i in range(len(nav_series)):
        if nav_series[0] > 0 and bench_series[0] > 0:
            port_cum = (nav_series[i] / nav_series[0] - 1) * 100
            bench_cum = (bench_series[i] / bench_series[0] - 1) * 100
            excess_series.append(round(port_cum - bench_cum, 2))
        else:
            excess_series.append(0)

    # Allocation history
    alloc_history = allocations.get(portfolio_id, [])

    return {
        "id": portfolio_id,
        "definition": portfolio_def,
        "allocations": alloc_history,
        "current_weights": current_weights,
        "nav_series": [{"date": d, "nav": n, "benchmark": b}
                       for d, n, b in zip(nav_dates, nav_series, bench_series)],
        "metrics": metrics,
        "monthly_returns": monthly_port,
        "benchmark_monthly": monthly_bench,
        "rolling_sharpe": r_sharpe,
        "rolling_beta": r_beta,
        "drawdown_series": [{"date": d, "drawdown": dd}
                            for d, dd in zip(nav_dates, dd_series)],
        "excess_series": [{"date": d, "excess": e}
                          for d, e in zip(nav_dates, excess_series)],
        "attribution": attribution,
    }


def compute_compare_data(allocations, prices, portfolios):
    """Compute comparison data across all portfolios."""
    result = {"portfolios": []}
    all_weights = {}

    for pid in portfolios:
        data = compute_portfolio_data(pid, allocations, prices, portfolios)
        if "error" not in data:
            result["portfolios"].append({
                "id": pid,
                "definition": data["definition"],
                "metrics": data["metrics"],
                "nav_series": data["nav_series"],
                "drawdown_series": data["drawdown_series"],
            })
            all_weights[pid] = data.get("current_weights", {})

    # Overlap matrix
    result["overlap"] = portfolio_overlap(all_weights)
    return result
