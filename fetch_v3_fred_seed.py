"""
Keyless St. Louis Fed (FRED) Historical Seed & Live Delta Fetcher for Soros V3 (`fetch_v3_fred_seed.py`).

Fetches public FRED CSV endpoints (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>`) in parallel,
saves local fast-boot CSVs into `data_v3_fred/` (<0.2s cold start, offline-safe), and exposes
`load_and_sync_fred_v3()` for live automatic delta updates inside Streamlit (`@st.cache_data(ttl=1800)`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import gzip
import io
import json
import os
import socket
from typing import Dict, Tuple
import urllib.request

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRED_DIR = os.path.join(BASE_DIR, "data_v3_fred")
FRED_BUNDLE_GZ = os.path.join(BASE_DIR, "fred_v3_seed_bundle.json.gz")

# Canonical keyless FRED series powering Layer 0 Liquidity Cycle, Bond Curve Tab, and Fiscal R-G Engine
FRED_SERIES_SPECS: Dict[str, dict] = {
    # Yield Curve & Policy Rates (Daily, % — full 1962/1976+ history for Pre-2000 vs Post-2000 OOS testing)
    "DTB3":            {"name": "3M Treasury Bill Rate",          "freq": "D", "start": "1962-01-01"},
    "DFF":             {"name": "Effective Fed Funds Rate",       "freq": "D", "start": "1962-01-01"},
    "DGS2":            {"name": "2Y Treasury Yield",              "freq": "D", "start": "1976-06-01"},
    "DGS5":            {"name": "5Y Treasury Yield",              "freq": "D", "start": "1962-01-01"},
    "DGS10":           {"name": "10Y Treasury Nominal Yield",     "freq": "D", "start": "1962-01-01"},
    "DGS30":           {"name": "30Y Treasury Nominal Yield",     "freq": "D", "start": "1977-02-01"},
    # Fisher Decomposition: Real Yields & Breakevens (Daily, % — full TIPS history 2003+)
    "DFII10":          {"name": "10Y TIPS Real Yield",            "freq": "D", "start": "2003-01-01"},
    "DFII30":          {"name": "30Y TIPS Real Yield",            "freq": "D", "start": "2010-01-01"},
    "T10YIE":          {"name": "10Y Inflation Breakeven",        "freq": "D", "start": "2003-01-01"},
    "T5YIE":           {"name": "5Y Inflation Breakeven",         "freq": "D", "start": "2003-01-01"},
    "T5YIFR":          {"name": "5Y5Y Forward Inflation",         "freq": "D", "start": "2003-01-01"},
    # Credit Spreads (Daily, %)
    "BAMLH0A0HYM2":    {"name": "US High-Yield Credit OAS",       "freq": "D", "start": "1996-12-31"},
    "BAMLC0A0CM":      {"name": "US Investment-Grade Credit OAS", "freq": "D", "start": "1996-12-31"},
    # Repo & Fed/Treasury Liquidity Plumbing
    "SOFR":            {"name": "Secured Overnight Financing Rate","freq": "D", "start": "2018-04-01"},
    "IORB":            {"name": "Interest on Reserve Balances",   "freq": "D", "start": "2021-07-01"},
    "IOER":            {"name": "Interest on Excess Reserves",    "freq": "D", "start": "2008-10-01"},
    "RPONTSYD":        {"name": "Standing Repo Facility (SRF)",   "freq": "D", "start": "2021-07-01"},
    "RRPONTSYD":       {"name": "Overnight Reverse Repo (ON RRP)","freq": "D", "start": "2013-09-01"},
    "WTREGEN":         {"name": "Treasury General Account (TGA)", "freq": "W", "start": "1986-01-01"},
    "WRESBAL":         {"name": "Bank Reserve Balances",          "freq": "W", "start": "1984-01-01"},
    "WALCL":           {"name": "Fed Total Balance Sheet Assets", "freq": "W", "start": "2002-12-01"},
    # Pillar 1 (CPI Veto) & Pillar 4 (Employment Override — full 1960/1967+ history)
    "CPIAUCSL":        {"name": "Headline CPI Index (SA)",        "freq": "M", "start": "1960-01-01"},
    "CPILFESL":        {"name": "Core CPI Index (SA)",            "freq": "M", "start": "1960-01-01"},
    "ICSA":            {"name": "Initial Jobless Claims",         "freq": "W", "start": "1967-01-01"},
    "IC4WSA":          {"name": "4-Week Avg Initial Claims",      "freq": "W", "start": "1967-01-01"},
    "CCSA":            {"name": "Continuing Jobless Claims",      "freq": "W", "start": "1967-01-01"},
    "UNRATE":          {"name": "U-3 Unemployment Rate",          "freq": "M", "start": "1960-01-01"},
    "PAYEMS":          {"name": "Total Nonfarm Payrolls (k)",     "freq": "M", "start": "1960-01-01"},
    # Sovereign Fiscal Dominance (R - G & Interest / Tax Receipts — full 1960+ history)
    "GDP":             {"name": "US Nominal GDP (SAAR $B)",       "freq": "Q", "start": "1960-01-01"},
    "GFDEBTN":         {"name": "US Gross Public Debt ($M)",      "freq": "Q", "start": "1966-01-01"},
    "A091RC1Q027SBEA": {"name": "Federal Interest Payments ($B)", "freq": "Q", "start": "1960-01-01"},
    "W006RC1Q027SBEA": {"name": "Federal Current Tax Receipts($B)","freq": "Q","start": "1960-01-01"},
}


def fetch_single_fred_series(series_id: str, start_date: str = "1990-01-01", timeout: int = 15) -> pd.Series:
    """Fetches a single public FRED series via fredgraph.csv with zero API key."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (SorosReflexivityV3/1.0)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty or len(df.columns) < 2:
        return pd.Series(dtype=float, name=series_id)
    dt_col, val_col = df.columns[0], df.columns[1]
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce").dt.tz_localize(None).dt.normalize()
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    s = df.dropna(subset=[dt_col, val_col]).set_index(dt_col)[val_col].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = series_id
    return s


def _fred_reachable() -> bool:
    try:
        socket.getaddrinfo("fred.stlouisfed.org", 443)
        return True
    except OSError:
        return False


def seed_all_fred_to_disk() -> dict:
    """Downloads full history for all FRED series in parallel and saves CSVs + manifest to `data_v3_fred/`."""
    os.makedirs(FRED_DIR, exist_ok=True)
    summary = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {
            pool.submit(fetch_single_fred_series, sid, spec["start"], 20): sid
            for sid, spec in FRED_SERIES_SPECS.items()
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                s = fut.result()
                if not s.empty:
                    out_p = os.path.join(FRED_DIR, f"{sid}.csv")
                    s.to_frame(name="Value").to_csv(out_p, index_label="Date")
                    summary[sid] = {
                        "rows": int(len(s)),
                        "first": str(s.index[0].date()),
                        "last": str(s.index[-1].date()),
                        "latest_val": round(float(s.iloc[-1]), 4),
                    }
                else:
                    summary[sid] = {"rows": 0, "error": "empty"}
            except Exception as exc:
                summary[sid] = {"rows": 0, "error": str(exc)}

    manifest = {
        "seeded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "series": summary,
    }
    with open(os.path.join(FRED_DIR, "manifest_fred_v3.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_and_sync_fred_v3(enable_live_fetch: bool = True) -> Tuple[Dict[str, pd.Series], dict]:
    """
    Loads local `data_v3_fred/` seed CSVs in <0.15s (auto-unpacking `fred_v3_seed_bundle.json.gz` on cloud cold boot)
    and delta-fetches recent FRED observations in parallel so Streamlit stays 100% live and resilient offline.
    """
    os.makedirs(FRED_DIR, exist_ok=True)
    if (not os.path.exists(os.path.join(FRED_DIR, "DGS10.csv"))) and os.path.exists(FRED_BUNDLE_GZ):
        try:
            with gzip.open(FRED_BUNDLE_GZ, "rt", encoding="utf-8") as gz_f:
                bundle_map = json.load(gz_f)
            for fname, content in bundle_map.items():
                with open(os.path.join(FRED_DIR, fname), "w", encoding="utf-8") as out_f:
                    out_f.write(content)
        except Exception:
            pass

    series_map: Dict[str, pd.Series] = {}

    for sid in FRED_SERIES_SPECS:
        p = os.path.join(FRED_DIR, f"{sid}.csv")
        if os.path.exists(p):
            try:
                df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                col = "Value" if "Value" in df.columns else df.columns[0]
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                s = s[~s.index.duplicated(keep="last")]
                s.name = sid
                series_map[sid] = s
            except Exception:
                series_map[sid] = pd.Series(dtype=float, name=sid)
        else:
            series_map[sid] = pd.Series(dtype=float, name=sid)

    status = {
        "fred_live_synced": False,
        "updated_series": 0,
        "total_series": len(FRED_SERIES_SPECS),
        "synced_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    if not enable_live_fetch or not _fred_reachable():
        return series_map, status

    def _delta_one(sid: str) -> Tuple[str, pd.Series]:
        existing = series_map.get(sid, pd.Series(dtype=float))
        if not existing.empty:
            # Monthly/quarterly series need ~120d overlap; daily/weekly need ~45d
            freq = FRED_SERIES_SPECS[sid]["freq"]
            lookback_days = 160 if freq in ("M", "Q") else 45
            start_dt = (existing.index[-1] - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        else:
            start_dt = FRED_SERIES_SPECS[sid]["start"]
            s_full = fetch_single_fred_series(sid, start_date=start_dt, timeout=20)
            if not s_full.empty:
                try:
                    s_full.to_frame(name="Value").to_csv(os.path.join(FRED_DIR, f"{sid}.csv"), index_label="Date")
                except Exception:
                    pass
            return sid, s_full
        return sid, fetch_single_fred_series(sid, start_date=start_dt, timeout=10)

    updated = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_delta_one, sid) for sid in FRED_SERIES_SPECS]
        for fut in as_completed(futs):
            try:
                sid, s_new = fut.result()
                if not s_new.empty:
                    old = series_map.get(sid, pd.Series(dtype=float))
                    if not old.empty:
                        merged = pd.concat([old[old.index < s_new.index[0]], s_new]).sort_index()
                        merged = merged[~merged.index.duplicated(keep="last")]
                    else:
                        merged = s_new
                    merged.name = sid
                    series_map[sid] = merged
                    updated += 1
            except Exception:
                continue

    status["updated_series"] = updated
    status["fred_live_synced"] = updated > 0
    return series_map, status


if __name__ == "__main__":
    m = seed_all_fred_to_disk()
    ok = sum(1 for v in m["series"].values() if v.get("rows", 0) > 0)
    print(f"Seeded {ok}/{len(FRED_SERIES_SPECS)} FRED series at {m['seeded_at_utc']}")
    for k, v in m["series"].items():
        print(f"  {k:16s}: {v}")
