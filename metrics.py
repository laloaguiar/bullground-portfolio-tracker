"""
metrics.py — All financial metrics for BullGround Portfolio Tracker.
Pure math functions operating on NAV series and return arrays.
Uses 252 trading days/year convention.
"""

import math
import numpy as np
from collections import defaultdict

TRADING_DAYS = 252


# ── Return calculations ────────────────────────────────────────────

def cumulative_return(nav_series):
    """(last / first - 1) * 100"""
    if len(nav_series) < 2:
        return 0.0
    return round((nav_series[-1] / nav_series[0] - 1) * 100, 2)


def annualized_return(nav_series, num_days=None):
    """((last/first)^(252/days) - 1) * 100"""
    if len(nav_series) < 2:
        return 0.0
    days = num_days if num_days else len(nav_series) - 1
    if days <= 0:
        return 0.0
    total_ret = nav_series[-1] / nav_series[0]
    if total_ret <= 0:
        return -100.0
    ann = (total_ret ** (TRADING_DAYS / days) - 1) * 100
    return round(ann, 2)


def period_return(nav_series, dates, start_date):
    """Return from start_date to end of series."""
    for i, d in enumerate(dates):
        if d >= start_date:
            if i < len(nav_series):
                return round((nav_series[-1] / nav_series[i] - 1) * 100, 2)
            break
    return 0.0


def daily_returns(nav_series):
    """Array of daily % changes."""
    if len(nav_series) < 2:
        return np.array([])
    arr = np.array(nav_series, dtype=float)
    return (arr[1:] / arr[:-1] - 1)


def monthly_returns(nav_series, dates):
    """Dict of {year_month_str: monthly_return_pct}."""
    if len(nav_series) < 2:
        return {}
    # Group by year-month
    months = defaultdict(list)
    for i, d in enumerate(dates):
        ym = d[:7]  # "YYYY-MM"
        months[ym].append(nav_series[i])
    result = {}
    sorted_months = sorted(months.keys())
    for i, ym in enumerate(sorted_months):
        vals = months[ym]
        if i == 0:
            # First month: use first value of the month
            if len(vals) >= 2:
                result[ym] = round((vals[-1] / vals[0] - 1) * 100, 2)
        else:
            prev_ym = sorted_months[i - 1]
            prev_last = months[prev_ym][-1]
            result[ym] = round((vals[-1] / prev_last - 1) * 100, 2)
    return result


# ── Risk metrics ───────────────────────────────────────────────────

def volatility(daily_rets):
    """Annualized volatility: std(daily_rets) * sqrt(252)"""
    if len(daily_rets) < 2:
        return 0.0
    return round(float(np.std(daily_rets, ddof=1) * math.sqrt(TRADING_DAYS)) * 100, 2)


def downside_deviation(daily_rets, rf_daily=0.0):
    """Annualized downside deviation."""
    if len(daily_rets) < 2:
        return 0.0
    excess = daily_rets - rf_daily
    downside = np.minimum(excess, 0)
    dd = float(np.sqrt(np.mean(downside ** 2)) * math.sqrt(TRADING_DAYS))
    return dd


def sharpe_ratio(daily_rets, rf_annual=0.045):
    """(annualized_return - rf) / volatility"""
    if len(daily_rets) < 20:
        return 0.0
    ann_ret = float(np.mean(daily_rets) * TRADING_DAYS)
    vol = float(np.std(daily_rets, ddof=1) * math.sqrt(TRADING_DAYS))
    if vol < 0.0001:
        return 0.0
    return round((ann_ret - rf_annual) / vol, 2)


def sortino_ratio(daily_rets, rf_annual=0.045):
    """(annualized_return - rf) / downside_deviation"""
    if len(daily_rets) < 20:
        return 0.0
    ann_ret = float(np.mean(daily_rets) * TRADING_DAYS)
    rf_daily = rf_annual / TRADING_DAYS
    dd = downside_deviation(daily_rets, rf_daily)
    if dd < 0.0001:
        return 0.0
    return round((ann_ret - rf_annual) / dd, 2)


def max_drawdown(nav_series, dates=None):
    """
    Returns dict: {max_dd, peak_date, trough_date, recovery_date, recovery_days}
    max_dd is negative percentage.
    """
    if len(nav_series) < 2:
        return {"max_dd": 0.0, "peak_date": None, "trough_date": None,
                "recovery_date": None, "recovery_days": 0}
    arr = np.array(nav_series, dtype=float)
    running_max = np.maximum.accumulate(arr)
    drawdowns = (arr - running_max) / running_max

    trough_idx = int(np.argmin(drawdowns))
    peak_idx = int(np.argmax(arr[:trough_idx + 1])) if trough_idx > 0 else 0
    max_dd = round(float(drawdowns[trough_idx]) * 100, 2)

    # Find recovery
    recovery_idx = None
    peak_val = arr[peak_idx]
    for i in range(trough_idx + 1, len(arr)):
        if arr[i] >= peak_val:
            recovery_idx = i
            break

    recovery_days = 0
    if recovery_idx is not None and trough_idx > 0:
        recovery_days = recovery_idx - trough_idx

    result = {"max_dd": max_dd, "recovery_days": recovery_days}
    if dates:
        result["peak_date"] = dates[peak_idx] if peak_idx < len(dates) else None
        result["trough_date"] = dates[trough_idx] if trough_idx < len(dates) else None
        result["recovery_date"] = dates[recovery_idx] if recovery_idx and recovery_idx < len(dates) else None
    return result


def drawdown_series(nav_series):
    """Array of drawdown percentages at each point (always <= 0)."""
    if len(nav_series) < 2:
        return []
    arr = np.array(nav_series, dtype=float)
    running_max = np.maximum.accumulate(arr)
    dd = ((arr - running_max) / running_max) * 100
    return [round(float(v), 2) for v in dd]


def calmar_ratio(ann_ret, max_dd_pct):
    """annualized_return / abs(max_drawdown)"""
    if abs(max_dd_pct) < 0.01:
        return 0.0
    return round(ann_ret / abs(max_dd_pct), 2)


def var_monthly(monthly_rets_dict, confidence=0.05):
    """Value at Risk: percentile of monthly returns."""
    vals = list(monthly_rets_dict.values())
    if len(vals) < 3:
        return 0.0
    return round(float(np.percentile(vals, confidence * 100)), 2)


def cvar_monthly(monthly_rets_dict, confidence=0.05):
    """Conditional VaR: mean of returns below VaR."""
    vals = sorted(monthly_rets_dict.values())
    if len(vals) < 3:
        return 0.0
    var = np.percentile(vals, confidence * 100)
    below = [v for v in vals if v <= var]
    if not below:
        return round(float(var), 2)
    return round(float(np.mean(below)), 2)


# ── Benchmark-relative metrics ─────────────────────────────────────

def beta(port_daily, bench_daily):
    """cov(port, bench) / var(bench)"""
    if len(port_daily) < 20 or len(bench_daily) < 20:
        return 1.0
    n = min(len(port_daily), len(bench_daily))
    p, b = port_daily[:n], bench_daily[:n]
    cov = float(np.cov(p, b)[0][1])
    var_b = float(np.var(b, ddof=1))
    if var_b < 1e-10:
        return 1.0
    return round(cov / var_b, 2)


def alpha_jensen(port_ann_ret, bench_ann_ret, beta_val, rf=0.045):
    """port_ret - (rf + beta * (bench_ret - rf))"""
    expected = rf * 100 + beta_val * (bench_ann_ret - rf * 100)
    return round(port_ann_ret - expected, 2)


def r_squared(port_daily, bench_daily):
    """correlation(port, bench)^2"""
    if len(port_daily) < 20 or len(bench_daily) < 20:
        return 0.0
    n = min(len(port_daily), len(bench_daily))
    corr = float(np.corrcoef(port_daily[:n], bench_daily[:n])[0][1])
    return round(corr ** 2, 3)


def information_ratio(port_daily, bench_daily):
    """(annualized excess return) / tracking_error"""
    if len(port_daily) < 20 or len(bench_daily) < 20:
        return 0.0
    n = min(len(port_daily), len(bench_daily))
    excess = port_daily[:n] - bench_daily[:n]
    ann_excess = float(np.mean(excess)) * TRADING_DAYS
    te = float(np.std(excess, ddof=1)) * math.sqrt(TRADING_DAYS)
    if te < 1e-10:
        return 0.0
    return round(ann_excess / te, 2)


def treynor_ratio(port_ann_ret, rf, beta_val):
    """(port_ret - rf) / beta"""
    if abs(beta_val) < 0.01:
        return 0.0
    return round((port_ann_ret / 100 - rf) / beta_val, 4)


def up_capture(port_daily, bench_daily):
    """When benchmark is up, what % does portfolio capture."""
    if len(port_daily) < 20 or len(bench_daily) < 20:
        return 100.0
    n = min(len(port_daily), len(bench_daily))
    up_mask = bench_daily[:n] > 0
    if not np.any(up_mask):
        return 100.0
    port_up = float(np.mean(port_daily[:n][up_mask]))
    bench_up = float(np.mean(bench_daily[:n][up_mask]))
    if abs(bench_up) < 1e-10:
        return 100.0
    return round((port_up / bench_up) * 100, 1)


def down_capture(port_daily, bench_daily):
    """When benchmark is down, what % does portfolio suffer."""
    if len(port_daily) < 20 or len(bench_daily) < 20:
        return 100.0
    n = min(len(port_daily), len(bench_daily))
    down_mask = bench_daily[:n] < 0
    if not np.any(down_mask):
        return 100.0
    port_down = float(np.mean(port_daily[:n][down_mask]))
    bench_down = float(np.mean(bench_daily[:n][down_mask]))
    if abs(bench_down) < 1e-10:
        return 100.0
    return round((port_down / bench_down) * 100, 1)


def batting_average(port_monthly, bench_monthly):
    """% of months portfolio outperforms benchmark."""
    common = set(port_monthly.keys()) & set(bench_monthly.keys())
    if not common:
        return 50.0
    wins = sum(1 for m in common if port_monthly[m] > bench_monthly[m])
    return round(wins / len(common) * 100, 1)


def win_rate(monthly_rets_dict):
    """% of months with positive return."""
    vals = list(monthly_rets_dict.values())
    if not vals:
        return 50.0
    positive = sum(1 for v in vals if v > 0)
    return round(positive / len(vals) * 100, 1)


def best_worst_month(monthly_rets_dict):
    """Returns {best: {return, date}, worst: {return, date}}"""
    if not monthly_rets_dict:
        return {"best": {"return": 0, "date": "N/A"}, "worst": {"return": 0, "date": "N/A"}}
    best_date = max(monthly_rets_dict, key=monthly_rets_dict.get)
    worst_date = min(monthly_rets_dict, key=monthly_rets_dict.get)
    return {
        "best": {"return": monthly_rets_dict[best_date], "date": best_date},
        "worst": {"return": monthly_rets_dict[worst_date], "date": worst_date}
    }


def skewness(daily_rets):
    """Skewness of return distribution."""
    if len(daily_rets) < 20:
        return 0.0
    n = len(daily_rets)
    mean = np.mean(daily_rets)
    std = np.std(daily_rets, ddof=1)
    if std < 1e-10:
        return 0.0
    skew = (n / ((n - 1) * (n - 2))) * np.sum(((daily_rets - mean) / std) ** 3)
    return round(float(skew), 2)


def kurtosis_excess(daily_rets):
    """Excess kurtosis (normal = 0)."""
    if len(daily_rets) < 20:
        return 0.0
    n = len(daily_rets)
    mean = np.mean(daily_rets)
    std = np.std(daily_rets, ddof=1)
    if std < 1e-10:
        return 0.0
    m4 = np.mean((daily_rets - mean) ** 4)
    kurt = m4 / (std ** 4) - 3
    return round(float(kurt), 2)


def consecutive_streaks(monthly_rets_dict):
    """Max consecutive positive and negative months."""
    vals = [monthly_rets_dict[k] for k in sorted(monthly_rets_dict.keys())]
    max_pos = max_neg = 0
    cur_pos = cur_neg = 0
    for v in vals:
        if v > 0:
            cur_pos += 1
            cur_neg = 0
        elif v < 0:
            cur_neg += 1
            cur_pos = 0
        else:
            cur_pos = 0
            cur_neg = 0
        max_pos = max(max_pos, cur_pos)
        max_neg = max(max_neg, cur_neg)
    return {"consecutive_wins": max_pos, "consecutive_losses": max_neg}


# ── Rolling metrics ────────────────────────────────────────────────

def rolling_sharpe(daily_rets, dates, rf_annual=0.045, window=252):
    """Rolling 12M Sharpe. Returns list of {date, value}."""
    if len(daily_rets) < window:
        return []
    result = []
    rf_daily = rf_annual / TRADING_DAYS
    for i in range(window, len(daily_rets) + 1):
        w = daily_rets[i - window:i]
        ann_ret = float(np.mean(w) * TRADING_DAYS)
        vol = float(np.std(w, ddof=1) * math.sqrt(TRADING_DAYS))
        sh = (ann_ret - rf_annual) / vol if vol > 1e-10 else 0
        # dates offset by 1 because daily_rets[0] corresponds to dates[1]
        date_idx = i  # i-th return corresponds to dates[i]
        if date_idx < len(dates):
            result.append({"date": dates[date_idx], "value": round(sh, 2)})
    return result


def rolling_beta(port_daily, bench_daily, dates, window=252):
    """Rolling 12M Beta. Returns list of {date, value}."""
    n = min(len(port_daily), len(bench_daily))
    if n < window:
        return []
    result = []
    for i in range(window, n + 1):
        pw = port_daily[i - window:i]
        bw = bench_daily[i - window:i]
        cov = float(np.cov(pw, bw)[0][1])
        var_b = float(np.var(bw, ddof=1))
        b = cov / var_b if var_b > 1e-10 else 1.0
        date_idx = i
        if date_idx < len(dates):
            result.append({"date": dates[date_idx], "value": round(b, 2)})
    return result


# ── Attribution ────────────────────────────────────────────────────

def position_attribution(weights, prices_start, prices_end, tickers):
    """
    For each position, calculate contribution to total return.
    weights: dict {ticker: weight} at period start
    prices_start/end: dict {ticker: price}
    Returns sorted list: [{ticker, contribution, return_pct, weight}]
    """
    result = []
    for t in tickers:
        if t == "_cash":
            continue
        w = weights.get(t, 0)
        if w <= 0:
            continue
        p0 = prices_start.get(t)
        p1 = prices_end.get(t)
        if p0 and p1 and p0 > 0:
            ret = (p1 / p0 - 1) * 100
            contrib = w * ret
            result.append({
                "ticker": t,
                "contribution": round(contrib, 2),
                "return_pct": round(ret, 2),
                "weight": round(w * 100, 1)
            })
    result.sort(key=lambda x: x["contribution"], reverse=True)
    return result


# ── Portfolio Overlap ──────────────────────────────────────────────

def portfolio_overlap(all_current_weights):
    """
    Compare current weights across all portfolios.
    all_current_weights: {portfolio_id: {ticker: weight}}
    Returns: {portA_portB: overlap_pct}
    """
    pids = sorted(all_current_weights.keys())
    result = {}
    for i, a in enumerate(pids):
        for j, b in enumerate(pids):
            if i >= j:
                continue
            wa = all_current_weights[a]
            wb = all_current_weights[b]
            common = set(wa.keys()) & set(wb.keys()) - {"_cash"}
            overlap = sum(min(wa.get(t, 0), wb.get(t, 0)) for t in common)
            result[f"{a}_{b}"] = round(overlap * 100, 1)
    return result


# ── Compute all metrics for a portfolio ────────────────────────────

def compute_all_metrics(nav_series, bench_nav, dates, monthly_port, monthly_bench, rf_annual=0.045):
    """Compute all metrics and return a dict."""
    if len(nav_series) < 5:
        return {}

    d_rets = daily_returns(nav_series)
    b_rets = daily_returns(bench_nav) if len(bench_nav) > 1 else np.array([])

    ann_ret = annualized_return(nav_series, len(nav_series) - 1)
    bench_ann_ret = annualized_return(bench_nav, len(bench_nav) - 1) if len(bench_nav) > 1 else 0
    beta_val = beta(d_rets, b_rets)
    max_dd = max_drawdown(nav_series, dates)
    bw = best_worst_month(monthly_port)
    streaks = consecutive_streaks(monthly_port)

    # YTD / MTD
    now = datetime.now()
    ytd_start = f"{now.year}-01-01"
    mtd_start = f"{now.year}-{now.month:02d}-01"
    ytd = period_return(nav_series, dates, ytd_start)
    mtd = period_return(nav_series, dates, mtd_start)
    bench_ytd = period_return(bench_nav, dates, ytd_start) if len(bench_nav) > 1 else 0
    bench_mtd = period_return(bench_nav, dates, mtd_start) if len(bench_nav) > 1 else 0

    return {
        "cumulative_return": cumulative_return(nav_series),
        "annualized_return": ann_ret,
        "ytd_return": ytd,
        "mtd_return": mtd,
        "sharpe": sharpe_ratio(d_rets, rf_annual),
        "sortino": sortino_ratio(d_rets, rf_annual),
        "max_drawdown": max_dd["max_dd"],
        "max_dd_recovery_days": max_dd["recovery_days"],
        "max_dd_peak": max_dd.get("peak_date"),
        "max_dd_trough": max_dd.get("trough_date"),
        "max_dd_recovery": max_dd.get("recovery_date"),
        "calmar": calmar_ratio(ann_ret, max_dd["max_dd"]),
        "var_monthly_5": var_monthly(monthly_port),
        "cvar_monthly_5": cvar_monthly(monthly_port),
        "beta": beta_val,
        "alpha": alpha_jensen(ann_ret, bench_ann_ret, beta_val, rf_annual),
        "r_squared": r_squared(d_rets, b_rets),
        "information_ratio": information_ratio(d_rets, b_rets),
        "treynor": treynor_ratio(ann_ret, rf_annual, beta_val),
        "up_capture": up_capture(d_rets, b_rets),
        "down_capture": down_capture(d_rets, b_rets),
        "batting_average": batting_average(monthly_port, monthly_bench),
        "win_rate": win_rate(monthly_port),
        "best_month": bw["best"],
        "worst_month": bw["worst"],
        "volatility": volatility(d_rets),
        "skewness": skewness(d_rets),
        "kurtosis": kurtosis_excess(d_rets),
        "consecutive_wins": streaks["consecutive_wins"],
        "consecutive_losses": streaks["consecutive_losses"],
        # Benchmark comparison values
        "bench_cumulative": cumulative_return(bench_nav) if len(bench_nav) > 1 else 0,
        "bench_annualized": bench_ann_ret,
        "bench_ytd": bench_ytd,
        "bench_mtd": bench_mtd,
        "bench_sharpe": sharpe_ratio(b_rets, rf_annual) if len(b_rets) > 20 else 0,
        "bench_sortino": sortino_ratio(b_rets, rf_annual) if len(b_rets) > 20 else 0,
        "bench_max_dd": max_drawdown(bench_nav)["max_dd"] if len(bench_nav) > 1 else 0,
        "bench_volatility": volatility(b_rets) if len(b_rets) > 1 else 0,
        "bench_win_rate": win_rate(monthly_bench) if monthly_bench else 0,
    }


# ── Helper for date import ─────────────────────────────────────────

from datetime import datetime

def period_return(nav_series, dates, start_date):
    """Return % from start_date to end of series."""
    for i, d in enumerate(dates):
        if d >= start_date:
            if i < len(nav_series) and nav_series[i] > 0:
                return round((nav_series[-1] / nav_series[i] - 1) * 100, 2)
            break
    return 0.0
