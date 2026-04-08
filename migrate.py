"""
migrate.py — One-time migration from Excel files to JSON store.
Run once: python migrate.py

Reads from: capital/jorge-baruch/Portfolios excel/
Writes to:  data/portfolios.json, data/allocations.json, data/trades.json
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta

try:
    import pandas as pd
    import openpyxl
except ImportError:
    print("Installing required packages...")
    os.system(f"{sys.executable} -m pip install pandas openpyxl")
    import pandas as pd
    import openpyxl

DATA_DIR = Path(__file__).parent / "data"
EXCEL_DIR = Path(__file__).parent.parent / "Portfolios excel"

# Ticker name mapping (Excel → yfinance)
TICKER_MAP = {
    "BRK.B": "BRK-B",
    "Efectivo": "_cash",
    "Cash": "_cash",
    "EFECTIVO": "_cash",
    "efectivo": "_cash",
}

# Tickers to skip (not real securities, Excel calculation artifacts)
SKIP_TICKERS = {
    "Beta Portfolio", "VaR 1 mes", "VaR 1 Mes", "BETA PORTFOLIO",
    "Rendimiento", "Retorno", "Desviación", "Sharpe", "Sortino",
    "Information Ratio", "Tracking Error",
}

# Portfolio definitions
PORTFOLIOS = {
    "conservador": {
        "name_es": "Conservador",
        "name_en": "Conservative",
        "benchmark": "SPLV",
        "inception": "2020-12-31",
        "cash_proxy": "JPST",
        "risk_level": 1
    },
    "conservador_moderado": {
        "name_es": "Conservador Moderado",
        "name_en": "Moderate Conservative",
        "benchmark": "SPLV",
        "inception": "2020-12-31",
        "cash_proxy": "JPST",
        "risk_level": 2
    },
    "moderado": {
        "name_es": "Moderado",
        "name_en": "Moderate",
        "benchmark": "SPY",
        "inception": "2020-12-31",
        "cash_proxy": "JPST",
        "risk_level": 3
    },
    "moderado_agresivo": {
        "name_es": "Moderado Agresivo",
        "name_en": "Moderate Aggressive",
        "benchmark": "SPY",
        "inception": "2020-12-31",
        "cash_proxy": "JPST",
        "risk_level": 4
    },
    "agresivo": {
        "name_es": "Agresivo",
        "name_en": "Aggressive",
        "benchmark": "QQQ",
        "inception": "2020-12-31",
        "cash_proxy": "JPST",
        "risk_level": 5
    }
}

# Hardcoded initial weights for Conservador (no Rebalanceos sheet)
CONSERVADOR_WEIGHTS = {
    "2020-12-31": {
        "HDV": 0.10, "IHI": 0.07, "ILF": 0.05, "QQQ": 0.10,
        "RSP": 0.15, "SCHD": 0.15, "TLT": 0.05,
        "VDC": 0.10, "VEU": 0.10, "VOO": 0.08, "_cash": 0.05
    }
}

# File mapping
FILES = {
    "conservador": "1. Portafolio conservador.xlsx",
    "conservador_moderado": "2. Portafolio conservador moderado.xlsx",
    "moderado": "3. Portafolio moderado.xlsx",
    "moderado_agresivo": "4. Portafolio moderado agresivo.xlsx",
    "agresivo": "5. Portafolio agresivo.xlsx",
}


def _map_ticker(name):
    """Map Excel ticker name to yfinance symbol."""
    if not name or not isinstance(name, str):
        return None
    name = name.strip()
    if name in SKIP_TICKERS or ' ' in name:
        return None
    if name in TICKER_MAP:
        return TICKER_MAP[name]
    return name


def _normalize_weights(weights):
    """Ensure weights sum to exactly 1.0."""
    total = sum(weights.values())
    if total <= 0:
        return weights
    if abs(total - 1.0) > 0.0001:
        factor = 1.0 / total
        return {k: round(v * factor, 6) for k, v in weights.items()}
    return weights


def _excel_date(serial):
    """Convert Excel serial date to string."""
    try:
        if isinstance(serial, datetime):
            return serial.strftime("%Y-%m-%d")
        if isinstance(serial, (int, float)):
            base = datetime(1899, 12, 30)
            return (base + timedelta(days=int(serial))).strftime("%Y-%m-%d")
        if isinstance(serial, str):
            # Try parsing
            for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"]:
                try:
                    return datetime.strptime(serial, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    continue
        return None
    except Exception:
        return None


def extract_rebalanceos(filepath, portfolio_id):
    """Extract all rebalance dates and weights from a Rebalanceos sheet."""
    try:
        wb = openpyxl.load_workbook(filepath, data_only=True)
        if "Rebalanceos" not in wb.sheetnames:
            print(f"  ⚠ No Rebalanceos sheet in {filepath.name}")
            return []

        ws = wb["Rebalanceos"]
        rows = list(ws.values)
        if not rows:
            return []

        # Strategy: scan for structure
        # The sheet typically has: Asset name | Weight | ... (possibly multiple date columns)
        allocations = []

        # Read all data into a DataFrame for easier processing
        df = pd.read_excel(filepath, sheet_name="Rebalanceos", header=None)

        # Find columns that contain weight data (values between 0 and 1)
        # and columns that contain ticker names
        weight_cols = []
        ticker_col = None

        for col in df.columns:
            vals = df[col].dropna()
            # Check if this column has ticker-like strings
            str_vals = [str(v).strip() for v in vals if isinstance(v, str) and len(str(v).strip()) > 0]
            num_vals = [v for v in vals if isinstance(v, (int, float)) and 0 < v <= 1]

            if len(str_vals) > 3 and any(t in str_vals for t in ["VOO", "SPY", "QQQ", "VDC", "AAPL", "AMZN", "Efectivo", "Cash"]):
                ticker_col = col
            elif len(num_vals) > 3:
                weight_cols.append(col)

        if ticker_col is None or not weight_cols:
            # Fallback: try first column as tickers, subsequent as weights
            ticker_col = 0
            weight_cols = [c for c in df.columns[1:] if df[c].dtype in ['float64', 'int64']]

        print(f"  Found ticker column: {ticker_col}, weight columns: {weight_cols}")

        # Extract tickers
        tickers = []
        for val in df[ticker_col]:
            t = _map_ticker(str(val) if val else None)
            tickers.append(t)

        # For each weight column, try to find the date and extract weights
        for wcol in weight_cols:
            weights = {}
            for i, t in enumerate(tickers):
                if t and i < len(df):
                    val = df.iloc[i][wcol]
                    if isinstance(val, (int, float)) and 0 < val <= 1:
                        weights[t] = float(val)

            if weights:
                # Try to find a date for this column
                # Check the header row or nearby
                date_str = None
                header_val = df.iloc[0][wcol] if 0 < len(df) else None
                if header_val:
                    date_str = _excel_date(header_val)

                if not date_str:
                    # Check if there's a date value in a row above the data
                    for row_idx in range(min(3, len(df))):
                        candidate = df.iloc[row_idx][wcol]
                        ds = _excel_date(candidate)
                        if ds and ds.startswith("20"):
                            date_str = ds
                            break

                if not date_str:
                    # Default: use inception date for first, or estimate
                    if not allocations:
                        date_str = "2020-12-31"
                    else:
                        date_str = "2025-06-01"  # Approximate

                weights = _normalize_weights(weights)
                allocations.append({"date": date_str, "weights": weights})
                print(f"  Rebalance {date_str}: {len(weights)} positions, total={sum(weights.values()):.4f}")

        # Sort by date
        allocations.sort(key=lambda x: x["date"])

        # Deduplicate dates (keep last)
        seen = {}
        for a in allocations:
            seen[a["date"]] = a
        allocations = sorted(seen.values(), key=lambda x: x["date"])

        return allocations

    except Exception as e:
        print(f"  ⚠ Error reading {filepath.name}: {e}")
        import traceback
        traceback.print_exc()
        return []


def run_migration():
    """Run the full migration from Excel to JSON."""
    print("=" * 60)
    print("BullGround Portfolio Tracker — Migration")
    print("=" * 60)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check Excel directory
    if not EXCEL_DIR.exists():
        print(f"⚠ Excel directory not found: {EXCEL_DIR}")
        print("Creating empty JSON files with portfolio definitions only...")
        _save("portfolios.json", PORTFOLIOS)
        _save("allocations.json", {})
        _save("trades.json", {"trades": []})
        return

    # Save portfolio definitions
    _save("portfolios.json", PORTFOLIOS)
    print("\n✓ Portfolio definitions saved")

    # Extract allocations from each file
    all_allocations = {}
    all_trades = []

    for pid, filename in FILES.items():
        filepath = EXCEL_DIR / filename
        print(f"\n─── {pid} ({filename}) ───")

        if not filepath.exists():
            print(f"  ⚠ File not found: {filepath}")
            continue

        if pid == "conservador":
            # Use hardcoded weights
            allocs = [{"date": d, "weights": w} for d, w in CONSERVADOR_WEIGHTS.items()]
            print(f"  Using hardcoded initial allocation: {len(allocs[0]['weights'])} positions")
        else:
            allocs = extract_rebalanceos(filepath, pid)

        if allocs:
            all_allocations[pid] = allocs
            print(f"  ✓ {len(allocs)} allocation(s) extracted")

            # Create trade log entries for rebalances
            for i, alloc in enumerate(allocs):
                trade = {
                    "id": f"migrated-{pid}-{i}",
                    "portfolio": pid,
                    "date": alloc["date"],
                    "type": "rebalance" if i > 0 else "inception",
                    "weights_before": allocs[i - 1]["weights"] if i > 0 else {},
                    "weights_after": alloc["weights"],
                    "note": f"Migrated from Excel — {'Initial allocation' if i == 0 else 'Rebalance'}",
                    "created_at": datetime.now().isoformat()
                }
                all_trades.append(trade)
        else:
            print(f"  ⚠ No allocations found")

    # Save
    _save("allocations.json", all_allocations)
    print(f"\n✓ Allocations saved: {sum(len(v) for v in all_allocations.values())} total entries")

    all_trades.sort(key=lambda x: x["date"])
    _save("trades.json", {"trades": all_trades})
    print(f"✓ Trade log saved: {len(all_trades)} entries")

    # Summary
    print("\n" + "=" * 60)
    print("MIGRATION SUMMARY")
    print("=" * 60)
    for pid in PORTFOLIOS:
        allocs = all_allocations.get(pid, [])
        n_allocs = len(allocs)
        n_tickers = len(allocs[-1]["weights"]) if allocs else 0
        print(f"  {pid:25s}: {n_allocs} allocation(s), {n_tickers} current positions")
    print(f"\nJSON files created in: {DATA_DIR}")
    print("=" * 60)


def _save(filename, data):
    path = DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    run_migration()
