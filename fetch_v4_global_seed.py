"""
Historical Seed Builder & Live Delta Loader for Soros V4 Global Clean-Macro Stack (`fetch_v4_global_seed.py`).

Builds & causally stitches multi-decade daily `TotalReturn` and `Price` series into `data_v4/`:
Core Global Clean-Macro Sleeves (+ `SGOV` 3M T-Bill Cash Sweep):
  1. `VOO`       : US Large-Cap Equities (`^GSPC` Total Return 1928+ -> `SPY` 1993+ -> `VOO` 2010+)
  2. `VXF`       : US Extended Market Mid/Small Completion (`^RUT` 1987+ -> `VEXMX` 1987+ -> `VXF` 2002+)
  3. `VGK`       : Developed Europe Equities (`^FTSE` + 3.5% Div 1984+ -> `VEURX` 1990+ -> `VGK` 2005+)
  4. `VPL`       : Developed Asia-Pacific Equities (`^N225` + 1.5% Div 1965+ -> `VPACX` 1990+ -> `VPL` 2005+)
  5. `VWO`       : Emerging Markets Equities (`^HSI` + 3.0% Div 1987+ -> `VEIEX` 1994+ -> `VWO` 2005+)
  6. `TLT`       : 20+Y Long-Term US Treasuries (20Y Constant-Maturity UST 1962+ -> `VUSTX` 1986+ -> `TLT` 2002+)
  7. `HY_CREDIT` : US High-Yield Corporate Credit (`VWEHX` 1978+ -> `HYG` 2007+)
  8. `GOLD`      : Physical Gold Bullion (`GC=F` 2000+ -> `GLD` 2004+, tracking spot oz aux)
  9. `COMMOD`    : Broad Diversified Physical Commodities (`^SPGSCI` 1984+ -> `DBC` 2006+, `DBC / PDBC`)
  10. `BTC`      : Bitcoin Spot (`CoinMetrics` 2010+ -> `BTC-USD`, tracking `IBIT` aux)

Additional Ablation Candidates (saved in `data_v4/` so Universe Ablation Audits are 100% reproducible):
  - `IEF`        : 7-10Y Intermediate US Treasuries (10Y Constant-Maturity UST 1962+ -> `VFITX` 1991+ -> `IEF` 2002+)
  - Sector ETFs  : `XLK` (`FSPTX` 1981+), `XLE` (`FSENX` 1981+), `XLF` (`FIDSX` 1981+),
                   `XLV` (`FSPHX` 1981+), `XLU` (`FSUTX` 1981+), `XLI` (1998+), `SMH` (`^SOX` 1994+)
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from live_data_loader import LONG_DIR, load_seed_and_sync_live, stitch_series

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_V4_DIR = os.path.join(BASE_DIR, "data_v4")
V4_BUNDLE_GZ = os.path.join(BASE_DIR, "v4_seed_bundle.json.gz")


def _with_div_carry(px_s: pd.Series, div_rate: float) -> pd.Series:
    px_s = pd.to_numeric(px_s, errors="coerce").dropna().sort_index()
    if px_s.empty:
        return px_s
    d_dt = px_s.index.to_series().diff().dt.days.fillna(1).clip(upper=7) / 365.25
    return (1.0 + px_s.pct_change().fillna(0.0) + div_rate * d_dt).cumprod() * 100.0


def _stitch_chain(*series_list: pd.Series) -> pd.Series:
    acc = pd.Series(dtype=float)
    for s in series_list:
        if s is not None and not s.dropna().empty:
            acc = stitch_series(acc, s) if not acc.empty else s.dropna().sort_index()
    return acc


def seed_all_v4_series() -> dict:
    os.makedirs(DATA_V4_DIR, exist_ok=True)

    # Load existing 1928/1962/2010 local long seeds for SP500, TLT, UST10Y, HY_CREDIT, BTC
    old_local: Dict[str, pd.DataFrame] = {}
    for k_old in ["SP500", "TLT", "UST10Y", "HY_CREDIT", "BTC", "GOLD"]:
        p = os.path.join(LONG_DIR, f"{k_old}.csv")
        if os.path.exists(p):
            df_o = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
            df_o.index = pd.to_datetime(df_o.index).tz_localize(None).normalize()
            old_local[k_old] = df_o

    yf_tickers = [
        "VOO", "SPY", "^GSPC", "^TNX",
        "VXF", "VEXMX", "^RUT",
        "VGK", "VEURX", "^FTSE",
        "VPL", "VPACX", "^N225",
        "VWO", "VEIEX", "^HSI",
        "TLT", "VUSTX",
        "IEF", "VGIT", "VFITX",
        "HYG", "VWEHX",
        "GLD", "IAU", "GC=F",
        "DBC", "PDBC", "^SPGSCI",
        "BTC-USD", "IBIT",
        "XLK", "XLE", "XLF", "XLV", "XLI", "XLU", "SMH", "^SOX",
        "FSPTX", "FSENX", "FIDSX", "FSPHX", "FSUTX",
    ]
    raw = yf.download(yf_tickers, start="1960-01-01", auto_adjust=False, group_by="ticker", progress=False, threads=True)

    def get_yf(tkr: str, col: str = "Adj Close") -> pd.Series:
        if raw is None or raw.empty:
            return pd.Series(dtype=float)
        if isinstance(raw.columns, pd.MultiIndex) and tkr in raw.columns.get_level_values(0):
            sub = raw[tkr]
            if col in sub.columns:
                s = pd.to_numeric(sub[col], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                return s[~s.index.duplicated(keep="last")].sort_index()
        return pd.Series(dtype=float)

    # Cloud-safe 1962+ Treasury & 2010+ BTC fallbacks if local `data_long/` is absent on Streamlit Cloud
    tnx = get_yf("^TNX", "Close")
    synth_10, synth_20 = pd.Series(dtype=float), pd.Series(dtype=float)
    if not tnx.empty:
        y10 = (tnx / 100.0).dropna()
        dt10 = y10.index.to_series().diff().dt.days.fillna(1).clip(upper=7) / 365.25
        y10_p = y10.shift(1)
        dy10 = y10 - y10_p
        dur10 = (1.0 - (1.0 + y10_p / 2.0) ** (-20.0)) / y10_p.clip(lower=0.001)
        synth_10 = (1.0 + (y10_p * dt10 - dur10 * dy10).fillna(0.0).clip(-0.15, 0.15)).cumprod() * 100.0
        y20 = ((tnx + 0.25) / 100.0).dropna()
        y20_p = y20.shift(1)
        dy20 = y20 - y20_p
        dur20 = (1.0 - (1.0 + y20_p / 2.0) ** (-40.0)) / y20_p.clip(lower=0.001)
        synth_20 = (1.0 + (y20_p * dt10 - dur20 * dy20).fillna(0.0).clip(-0.20, 0.20)).cumprod() * 100.0

    sp_early_tr = old_local["SP500"]["TotalReturn"] if "SP500" in old_local else _with_div_carry(get_yf("^GSPC", "Close"), 0.032)
    tlt_early_tr = old_local["TLT"]["TotalReturn"] if "TLT" in old_local else synth_20
    ief_early_tr = old_local["UST10Y"]["TotalReturn"] if "UST10Y" in old_local else synth_10
    hy_early_tr = old_local["HY_CREDIT"]["TotalReturn"] if "HY_CREDIT" in old_local else pd.Series(dtype=float)
    if "BTC" in old_local:
        btc_early = old_local["BTC"]["TotalReturn"]
    else:
        btc_early = pd.Series(dtype=float)
        try:
            import urllib.request
            req = urllib.request.Request("https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                cm_csv = pd.read_csv(resp, usecols=lambda c: c in ("time", "PriceUSD"), low_memory=False)
            cm_csv["time"] = pd.to_datetime(cm_csv["time"], errors="coerce").dt.tz_localize(None).dt.normalize()
            btc_early = pd.to_numeric(cm_csv.set_index("time")["PriceUSD"], errors="coerce").dropna().sort_index()
        except Exception:
            pass

    # Build spliced (TotalReturn, DisplayPrice) pairs anchored to live tradable ETF share prices (spot $ for BTC)
    definitions = [
        # --- 10 CORE V4 GLOBAL CLEAN-MACRO SLEEVES ---
        (
            "VOO", "US Large-Cap Equities (VOO)", "VOO", "World Equities", "VOO", "$", True,
            _stitch_chain(sp_early_tr, get_yf("SPY", "Adj Close"), get_yf("VOO", "Adj Close")),
            _stitch_chain(sp_early_tr, get_yf("SPY", "Close"), get_yf("VOO", "Close")),
        ),
        (
            "VXF", "US Mid & Small Completion (VXF)", "VXF", "World Equities", "VXF", "$", True,
            _stitch_chain(_with_div_carry(get_yf("^RUT", "Close"), 0.015), get_yf("VEXMX", "Adj Close"), get_yf("VXF", "Adj Close")),
            _stitch_chain(get_yf("^RUT", "Close"), get_yf("VEXMX", "Close"), get_yf("VXF", "Close")),
        ),
        (
            "VGK", "Developed Europe Equities (VGK)", "VGK", "World Equities", "VGK", "$", True,
            _stitch_chain(_with_div_carry(get_yf("^FTSE", "Close"), 0.035), get_yf("VEURX", "Adj Close"), get_yf("VGK", "Adj Close")),
            _stitch_chain(get_yf("^FTSE", "Close"), get_yf("VEURX", "Close"), get_yf("VGK", "Close")),
        ),
        (
            "VPL", "Developed Asia-Pacific Equities (VPL)", "VPL", "World Equities", "VPL", "$", True,
            _stitch_chain(_with_div_carry(get_yf("^N225", "Close"), 0.015), get_yf("VPACX", "Adj Close"), get_yf("VPL", "Adj Close")),
            _stitch_chain(get_yf("^N225", "Close"), get_yf("VPACX", "Close"), get_yf("VPL", "Close")),
        ),
        (
            "VWO", "Emerging Markets Equities (VWO)", "VWO", "World Equities", "VWO", "$", True,
            _stitch_chain(_with_div_carry(get_yf("^HSI", "Close"), 0.030), get_yf("VEIEX", "Adj Close"), get_yf("VWO", "Adj Close")),
            _stitch_chain(get_yf("^HSI", "Close"), get_yf("VEIEX", "Close"), get_yf("VWO", "Close")),
        ),
        (
            "TLT", "20+Y Long-Term US Treasuries (TLT)", "TLT", "Bonds & Credit", "TLT", "$", True,
            _stitch_chain(tlt_early_tr, get_yf("VUSTX", "Adj Close"), get_yf("TLT", "Adj Close")),
            _stitch_chain(tlt_early_tr, get_yf("VUSTX", "Close"), get_yf("TLT", "Close")),
        ),
        (
            "HY_CREDIT", "US High-Yield Corporate Credit (HYG)", "HYG", "Bonds & Credit", "HYG", "$", True,
            _stitch_chain(hy_early_tr, get_yf("VWEHX", "Adj Close"), get_yf("HYG", "Adj Close")),
            _stitch_chain(hy_early_tr, get_yf("VWEHX", "Close"), get_yf("HYG", "Close")),
        ),
        (
            "GOLD", "Physical Gold Bullion (GLD / IAU)", "Gold (GLD)", "Real Assets & Hard Money", "GLD / IAU", "$", True,
            _stitch_chain(get_yf("GC=F", "Close"), get_yf("GLD", "Adj Close")),
            _stitch_chain(get_yf("GC=F", "Close"), get_yf("GLD", "Close")),
        ),
        (
            "COMMOD", "Broad Diversified Commodities (DBC / PDBC)", "Commodities (DBC)", "Real Assets & Hard Money", "DBC / PDBC", "$", True,
            _stitch_chain(get_yf("^SPGSCI", "Close"), get_yf("DBC", "Adj Close")),
            _stitch_chain(get_yf("^SPGSCI", "Close"), get_yf("DBC", "Close")),
        ),
        (
            "BTC", "Bitcoin Spot (BTC / IBIT)", "BTC", "Real Assets & Hard Money", "IBIT / BTC-USD", "$", True,
            _stitch_chain(btc_early, get_yf("BTC-USD", "Close")),
            _stitch_chain(btc_early, get_yf("BTC-USD", "Close")),
        ),
        # --- CANDIDATE OVERLAYS FOR STRICT ABLATION TOURNAMENT ---
        (
            "IEF", "7–10Y Intermediate US Treasuries (IEF / VGIT)", "IEF", "Bonds & Credit", "IEF / VGIT", "$", False,
            _stitch_chain(ief_early_tr, get_yf("VFITX", "Adj Close"), get_yf("IEF", "Adj Close")),
            _stitch_chain(ief_early_tr, get_yf("VFITX", "Close"), get_yf("IEF", "Close")),
        ),
        (
            "XLK", "US Technology Sector (XLK)", "XLK", "US Sector Candidates", "XLK", "$", False,
            _stitch_chain(get_yf("FSPTX", "Adj Close"), get_yf("XLK", "Adj Close")),
            _stitch_chain(get_yf("FSPTX", "Close"), get_yf("XLK", "Close")),
        ),
        (
            "XLE", "US Energy Sector (XLE)", "XLE", "US Sector Candidates", "XLE", "$", False,
            _stitch_chain(get_yf("FSENX", "Adj Close"), get_yf("XLE", "Adj Close")),
            _stitch_chain(get_yf("FSENX", "Close"), get_yf("XLE", "Close")),
        ),
        (
            "XLF", "US Financials Sector (XLF)", "XLF", "US Sector Candidates", "XLF", "$", False,
            _stitch_chain(get_yf("FIDSX", "Adj Close"), get_yf("XLF", "Adj Close")),
            _stitch_chain(get_yf("FIDSX", "Close"), get_yf("XLF", "Close")),
        ),
        (
            "XLV", "US Health Care Sector (XLV)", "XLV", "US Sector Candidates", "XLV", "$", False,
            _stitch_chain(get_yf("FSPHX", "Adj Close"), get_yf("XLV", "Adj Close")),
            _stitch_chain(get_yf("FSPHX", "Close"), get_yf("XLV", "Close")),
        ),
        (
            "XLI", "US Industrials Sector (XLI)", "XLI", "US Sector Candidates", "XLI", "$", False,
            get_yf("XLI", "Adj Close"),
            get_yf("XLI", "Close"),
        ),
        (
            "XLU", "US Utilities Sector (XLU)", "XLU", "US Sector Candidates", "XLU", "$", False,
            _stitch_chain(get_yf("FSUTX", "Adj Close"), get_yf("XLU", "Adj Close")),
            _stitch_chain(get_yf("FSUTX", "Close"), get_yf("XLU", "Close")),
        ),
        (
            "SMH", "Semiconductors Sector (SMH)", "SMH", "US Sector Candidates", "SMH", "$", False,
            _stitch_chain(get_yf("^SOX", "Close"), get_yf("SMH", "Adj Close")),
            _stitch_chain(get_yf("^SOX", "Close"), get_yf("SMH", "Close")),
        ),
    ]

    gold_spot_oz = get_yf("GC=F", "Close")
    ibit_px = get_yf("IBIT", "Close")

    manifest_v4 = {
        "seeded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cash_sweep_etf": "SGOV / BIL (0–3M US Treasury Bills)",
        "assets": {},
    }

    for key, name, short, cat, etf, unit, is_core, tr_s, px_s in definitions:
        df = pd.DataFrame({"TotalReturn": tr_s, "Price": px_s}).sort_index()
        df["Price"] = df["Price"].ffill().fillna(df["TotalReturn"])
        if key == "GOLD" and not gold_spot_oz.empty:
            df["AuxGoldOz"] = gold_spot_oz.reindex(df.index).ffill()
        if key == "BTC" and not ibit_px.empty:
            df["AuxIBIT"] = ibit_px.reindex(df.index).ffill()
        df = df.dropna(subset=["TotalReturn"])
        out_path = os.path.join(DATA_V4_DIR, f"{key}.csv")
        df.to_csv(out_path, index_label="Date")
        yrs = round((df.index[-1] - df.index[0]).days / 365.25, 1) if len(df) > 1 else 0.0
        manifest_v4["assets"][key] = {
            "key": key,
            "name": name,
            "short": short,
            "category": cat,
            "etf": etf,
            "unit": unit,
            "is_core": is_core,
            "file": f"{key}.csv",
            "rows": len(df),
            "first": str(df.index[0].date()),
            "last": str(df.index[-1].date()),
            "years": yrs,
            "latest_px": round(float(df["Price"].iloc[-1]), 2),
        }

    with open(os.path.join(DATA_V4_DIR, "manifest_v4.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_v4, f, indent=2)
    return manifest_v4


LIVE_V4_YF_TICKERS: Dict[str, dict] = {
    "VOO":       {"tr": "VOO",     "px": "VOO",     "aux": None},
    "VXF":       {"tr": "VXF",     "px": "VXF",     "aux": None},
    "VGK":       {"tr": "VGK",     "px": "VGK",     "aux": None},
    "VPL":       {"tr": "VPL",     "px": "VPL",     "aux": None},
    "VWO":       {"tr": "VWO",     "px": "VWO",     "aux": None},
    "TLT":       {"tr": "TLT",     "px": "TLT",     "aux": None},
    "HY_CREDIT": {"tr": "HYG",     "px": "HYG",     "aux": None},
    "GOLD":      {"tr": "GLD",     "px": "GLD",     "aux": ("AuxGoldOz", "GC=F")},
    "COMMOD":    {"tr": "DBC",     "px": "DBC",     "aux": None},
    "BTC":       {"tr": "BTC-USD", "px": "BTC-USD", "aux": ("AuxIBIT", "IBIT")},
    "IEF":       {"tr": "IEF",     "px": "IEF",     "aux": None},
    "XLK":       {"tr": "XLK",     "px": "XLK",     "aux": None},
    "XLE":       {"tr": "XLE",     "px": "XLE",     "aux": None},
    "XLF":       {"tr": "XLF",     "px": "XLF",     "aux": None},
    "XLV":       {"tr": "XLV",     "px": "XLV",     "aux": None},
    "XLI":       {"tr": "XLI",     "px": "XLI",     "aux": None},
    "XLU":       {"tr": "XLU",     "px": "XLU",     "aux": None},
    "SMH":       {"tr": "SMH",     "px": "SMH",     "aux": None},
}


def load_v4_seeds_and_sync(
    include_candidates: bool = False,
    enable_live_fetch: bool = True,
) -> Tuple[dict, Dict[str, pd.DataFrame], dict, dict]:
    """
    Loads V4 Global Stack CSVs from `data_v4/` (bootstrapping online if absent), delta-syncs live Yahoo Finance bars,
    and pairs with `macro_raw` + `cm_df` from `load_seed_and_sync_live` without touching V2 or V3 files.
    """
    manifest_path = os.path.join(DATA_V4_DIR, "manifest_v4.json")
    if not os.path.exists(manifest_path):
        if os.path.exists(V4_BUNDLE_GZ):
            os.makedirs(DATA_V4_DIR, exist_ok=True)
            with gzip.open(V4_BUNDLE_GZ, "rt", encoding="utf-8") as gz_f:
                bmap = json.load(gz_f)
            for fname, content in bmap.items():
                with open(os.path.join(DATA_V4_DIR, fname), "w", encoding="utf-8") as out_f:
                    out_f.write(content)
        if not os.path.exists(manifest_path):
            seed_all_v4_series()

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_v4 = json.load(f)

    # Reuse macro_raw (^IRX, ^TNX, DXY, VIX, MOVE) and CoinMetrics MVRV from live_data_loader
    _, _, macro_raw, extra = load_seed_and_sync_live(enable_live_fetch=enable_live_fetch)

    asset_dfs: Dict[str, pd.DataFrame] = {}
    min_last_dt = pd.Timestamp.max
    for k, meta in manifest_v4["assets"].items():
        if (not include_candidates) and (not meta.get("is_core", True)) and k != "IEF":
            # Always keep IEF loaded if needed for credit_ratio benchmark; load sectors when include_candidates=True
            continue
        p = os.path.join(DATA_V4_DIR, meta["file"])
        df = pd.read_csv(p, index_col=0, parse_dates=True).sort_index()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df["TotalReturn"] = pd.to_numeric(df["TotalReturn"], errors="coerce")
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
        df = df.dropna(subset=["TotalReturn"])
        asset_dfs[k] = df
        if not df.empty and df.index[-1] < min_last_dt:
            min_last_dt = df.index[-1]

    if enable_live_fetch:
        try:
            start_str = (min_last_dt - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            tkrs = set()
            for k in asset_dfs:
                spec = LIVE_V4_YF_TICKERS.get(k)
                if spec:
                    tkrs.add(spec["tr"])
                    tkrs.add(spec["px"])
                    if spec["aux"]:
                        tkrs.add(spec["aux"][1])
            raw = yf.download(sorted(tkrs), start=start_str, auto_adjust=False, group_by="ticker", progress=False, threads=True)
            if raw is not None and not raw.empty:
                def _g(t: str, c: str) -> pd.Series:
                    if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0) and c in raw[t].columns:
                        s = pd.to_numeric(raw[t][c], errors="coerce").dropna()
                        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                        return s[~s.index.duplicated(keep="last")].sort_index()
                    return pd.Series(dtype=float)

                for k, df in list(asset_dfs.items()):
                    spec = LIVE_V4_YF_TICKERS.get(k)
                    if not spec:
                        continue
                    tr_new = _g(spec["tr"], "Adj Close")
                    px_new = _g(spec["px"], "Close")
                    if tr_new.empty:
                        continue
                    new_tr = stitch_series(df["TotalReturn"], tr_new)
                    new_px = stitch_series(df["Price"], px_new) if not px_new.empty else df["Price"].reindex(new_tr.index).ffill()
                    rebuilt = pd.DataFrame({"TotalReturn": new_tr, "Price": new_px}).sort_index()
                    rebuilt["Price"] = rebuilt["Price"].ffill().fillna(rebuilt["TotalReturn"])
                    if spec["aux"]:
                        col_aux, tkr_aux = spec["aux"]
                        old_aux = df[col_aux] if col_aux in df.columns else pd.Series(dtype=float)
                        aux_new = _g(tkr_aux, "Close")
                        rebuilt[col_aux] = pd.concat([old_aux, aux_new]).sort_index().loc[lambda x: ~x.index.duplicated(keep="last")].reindex(rebuilt.index).ffill()
                    asset_dfs[k] = rebuilt.dropna(subset=["TotalReturn"])
        except Exception:
            pass

    return manifest_v4, asset_dfs, macro_raw, extra


if __name__ == "__main__":
    m = seed_all_v4_series()
    print(f"Seeded {len(m['assets'])} V4 series at {m['seeded_at_utc']}:")
    for k, v in m["assets"].items():
        tag = "CORE" if v["is_core"] else "CAND"
        print(f"  [{tag}] {k:10s} ({v['etf']:14s}): rows={v['rows']:5d} | {v['first']} -> {v['last']} ({v['years']:4.1f}y) | px=${v['latest_px']}")
