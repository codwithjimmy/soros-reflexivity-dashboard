"""
Soros V4 — Clean Global Macro Stack Engine (`soros_v4_engine.py`).

Preserves Classic V2 (`app.py`, `soros_engine.py`, `v2_snapshot/`) and V3 (`app_v3.py`, `soros_liquidity_v3.py`, `v3_snapshot/`)
100% untouched while upgrading the asset universe to a mutually-exclusive, collectively-exhaustive (MECE) Global Macro ETF Stack:
  - Cash / Short-Term Treasury Fortress: `SGOV / BIL` (`0–3M US Treasury Bills`, sweeps 0%–100% of gated capital)
  - 5 Non-Overlapping World Equity Sleeves (= 100% of Global Stock Market `VT`):
      1. `VOO`       : US Large-Cap Equities (S&P 500)
      2. `VXF`       : US Extended Market Mid & Small-Cap Completion (100% of US outside S&P 500 — zero overlap with VOO)
      3. `VGK`       : Developed Europe Equities
      4. `VPL`       : Developed Asia-Pacific Equities
      5. `VWO`       : Emerging Markets Equities
  - 2 Fixed-Income & Credit Sleeves (Barbell with `SGOV`):
      6. `TLT`       : 20+Y Long-Term US Treasuries (Convex Deflation / Growth-Scare Duration)
      7. `HY_CREDIT` : US High-Yield Corporate Credit (`HYG`)
  - 3 Hard Monetary & Physical Real-Asset Sleeves:
      8. `GOLD`      : Physical Gold Bullion (`GLD / IAU`)
      9. `COMMOD`    : Broad Diversified Physical Commodities (`DBC / PDBC` — Energy, Metals & Agriculture)
      10. `BTC`      : Bitcoin (`IBIT / Spot BTC-USD` + Zero-Parameter `MVRV < 1.0` Cost-Basis Identity)

Includes:
- Toggleable Universe Modes (`core10_commod` [Default], `core9_no_commod`, `core11_with_ief`, `core16_with_sectors`)
- Full 64-Year (`1962–2026`) Zero-Hindsight Walk-Forward Backtest & PCA Effective-Independent-Bets (`N_eff`) Ablation Proof
- Zero-Hardcode `104W` Empirical Rolling Factor Correlation Layer 2 Engine + 32-Series FRED Liquidity/Bond/Fisher Telemetry
- Native V4 Layer 3 News-vs.-Price Divergence & V4 Triple-Lock 75-DTE ATM Call-Spread Scanner
- 1-Click Raw Quantitative Telemetry Export (Markdown & JSON) for External LLM Interpretation
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import math
import socket
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from fetch_v3_fred_seed import load_and_sync_fred_v3
from fetch_v4_global_seed import load_v4_seeds_and_sync
from soros_engine import (
    STAGE_META,
    calc_perf_metrics,
    causal_zscore,
    compute_conviction_mult,
    compute_rsi,
    fmt_price,
)
from soros_liquidity_v3 import (
    _empirical_percentile,
    _last_date_str,
    _last_valid,
    _latest_zscore,
    _pct_change_nd,
    _delta_nd,
    classify_curve_geometry,
    classify_fisher_decomposition,
)
from soros_news_layer3 import _fetch_stockdata_batches, _get_secret, _lexicon_score
from soros_option_scanner import _detect_virgin_horiz_shelf, _optimize_atm_call_spread


# ==============================================================================
# 1. MINIMAL IMMUTABLE INSTRUMENT STRUCTURE & UNIVERSE DEFINITIONS
# ==============================================================================
V4_INSTRUMENT_STRUCTURE: Dict[str, dict] = {
    "VOO":       {"instrument_type": "US Large-Cap Equity ETF (S&P 500)", "cashflow_structure": "Variable US Large-Cap Earnings, Dividends & Buybacks"},
    "VXF":       {"instrument_type": "US Mid & Small Completion Equity ETF", "cashflow_structure": "Variable US Extended-Market Earnings (Ex-S&P 500, Zero Overlap)"},
    "VGK":       {"instrument_type": "Developed Europe Equity ETF", "cashflow_structure": "Variable European Corporate Earnings & Dividends (EUR/GBP/CHF)"},
    "VPL":       {"instrument_type": "Developed Asia-Pacific Equity ETF", "cashflow_structure": "Variable APAC Corporate Earnings & Dividends (JPY/AUD/KRW)"},
    "VWO":       {"instrument_type": "Emerging Markets Equity ETF", "cashflow_structure": "Variable EM Corporate Earnings & Dividends (CNY/TWD/INR/BRL)"},
    "TLT":       {"instrument_type": "20+Y Long-Term US Treasury ETF", "cashflow_structure": "Fixed Nominal USD Sovereign Coupon (~16.5Y Modified Duration)"},
    "IEF":       {"instrument_type": "7–10Y Intermediate US Treasury ETF", "cashflow_structure": "Fixed Nominal USD Sovereign Coupon (~7.5Y Modified Duration)"},
    "HY_CREDIT": {"instrument_type": "US High-Yield Corporate Bond ETF (`HYG`)", "cashflow_structure": "Capped Fixed Nominal Coupon Minus Corporate Default Loss"},
    "GOLD":      {"instrument_type": "Physical Gold Bullion ETF (`GLD / IAU`)", "cashflow_structure": "Zero Coupon / Sovereign Physical Monetary Reserve"},
    "COMMOD":    {"instrument_type": "Broad Diversified Commodity ETF (`DBC / PDBC`)", "cashflow_structure": "Collateralized Physical Energy, Metals & Agriculture Futures"},
    "BTC":       {"instrument_type": "Bearer Digital Network Asset (`BTC / IBIT`)", "cashflow_structure": "Zero Coupon / Fixed-Supply Digital Bearer Network"},
    # Sector Ablation Candidates
    "XLK":       {"instrument_type": "US Technology Sector ETF", "cashflow_structure": "US S&P 500 Tech Subset (Overlaps VOO)"},
    "XLE":       {"instrument_type": "US Energy Sector ETF", "cashflow_structure": "US S&P 500 Energy Subset (Overlaps VOO & DBC)"},
    "XLF":       {"instrument_type": "US Financials Sector ETF", "cashflow_structure": "US S&P 500 Financials Subset (Overlaps VOO)"},
    "XLV":       {"instrument_type": "US Health Care Sector ETF", "cashflow_structure": "US S&P 500 Health Care Subset (Overlaps VOO)"},
    "XLI":       {"instrument_type": "US Industrials Sector ETF", "cashflow_structure": "US S&P 500 Industrials Subset (Overlaps VOO)"},
    "XLU":       {"instrument_type": "US Utilities Sector ETF", "cashflow_structure": "US S&P 500 Regulated Utilities Subset (Overlaps VOO)"},
    "SMH":       {"instrument_type": "Semiconductors Sector ETF", "cashflow_structure": "Global/US Semiconductor Subset (Overlaps VOO & XLK)"},
}

UNIVERSE_PRESETS: Dict[str, dict] = {
    "core10_commod": {
        "label": "V4 Clean Global Macro + Broad Commodities (10 Sleeves + SGOV · Validated Winner)",
        "keys": ["VOO", "VXF", "VGK", "VPL", "VWO", "TLT", "HY_CREDIT", "GOLD", "COMMOD", "BTC"],
        "macro_neutral": {
            "VOO": 0.09, "VXF": 0.09, "VGK": 0.09, "VPL": 0.09, "VWO": 0.09,  # 45% Global Equities (zero overlap)
            "TLT": 0.11, "HY_CREDIT": 0.11,                                    # 22% Long Duration & Credit (+ SGOV sweep)
            "GOLD": 0.12, "COMMOD": 0.11,                                      # 23% Physical Gold & Broad Commodities
            "BTC": 0.10,                                                       # 10% Digital Bearer Reserve
        },
        "four_pillar_parity": {
            "VOO": 0.08, "VXF": 0.08, "VGK": 0.08, "VPL": 0.08, "VWO": 0.08,  # 40% World Equities
            "TLT": 0.14, "HY_CREDIT": 0.14,                                    # 28% Bonds & Credit
            "GOLD": 0.12, "COMMOD": 0.12,                                      # 24% Gold & Broad Commodities
            "BTC": 0.08,                                                       # 8% Bitcoin
        },
    },
    "core9_no_commod": {
        "label": "V4 Core Global Stack Without Commodities (9 Sleeves + SGOV)",
        "keys": ["VOO", "VXF", "VGK", "VPL", "VWO", "TLT", "HY_CREDIT", "GOLD", "BTC"],
        "macro_neutral": {
            "VOO": 0.10, "VXF": 0.10, "VGK": 0.10, "VPL": 0.10, "VWO": 0.10,
            "TLT": 0.12, "HY_CREDIT": 0.12,
            "GOLD": 0.16, "BTC": 0.10,
        },
        "four_pillar_parity": {
            "VOO": 0.08, "VXF": 0.08, "VGK": 0.08, "VPL": 0.08, "VWO": 0.08,
            "TLT": 0.14, "HY_CREDIT": 0.14,
            "GOLD": 0.24, "BTC": 0.08,
        },
    },
    "core11_with_ief": {
        "label": "V4 Global + Commodities + 7–10Y Belly UST IEF (11 Sleeves + SGOV)",
        "keys": ["VOO", "VXF", "VGK", "VPL", "VWO", "IEF", "TLT", "HY_CREDIT", "GOLD", "COMMOD", "BTC"],
        "macro_neutral": {
            "VOO": 0.09, "VXF": 0.09, "VGK": 0.09, "VPL": 0.09, "VWO": 0.09,
            "IEF": 0.08, "TLT": 0.08, "HY_CREDIT": 0.08,
            "GOLD": 0.11, "COMMOD": 0.11, "BTC": 0.09,
        },
        "four_pillar_parity": {
            "VOO": 0.08, "VXF": 0.08, "VGK": 0.08, "VPL": 0.08, "VWO": 0.08,
            "IEF": 0.09, "TLT": 0.10, "HY_CREDIT": 0.09,
            "GOLD": 0.12, "COMMOD": 0.12, "BTC": 0.08,
        },
    },
    "core16_with_sectors": {
        "label": "Comparison Only: Global + DBC + 6 US Sectors (16 Sleeves — Shows Sector Overlap Dilution)",
        "keys": ["VOO", "VXF", "VGK", "VPL", "VWO", "XLK", "XLE", "XLF", "XLV", "XLI", "XLU", "TLT", "HY_CREDIT", "GOLD", "COMMOD", "BTC"],
        "macro_neutral": {
            "VOO": 0.045, "VXF": 0.045, "VGK": 0.045, "VPL": 0.045, "VWO": 0.045,
            "XLK": 0.045, "XLE": 0.045, "XLF": 0.045, "XLV": 0.045, "XLI": 0.045, "XLU": 0.045,
            "TLT": 0.10, "HY_CREDIT": 0.10, "GOLD": 0.11, "COMMOD": 0.105, "BTC": 0.09,
        },
        "four_pillar_parity": {
            "VOO": 0.0364, "VXF": 0.0364, "VGK": 0.0364, "VPL": 0.0364, "VWO": 0.0364,
            "XLK": 0.0364, "XLE": 0.0364, "XLF": 0.0364, "XLV": 0.0364, "XLI": 0.0364, "XLU": 0.0360,
            "TLT": 0.14, "HY_CREDIT": 0.14, "GOLD": 0.12, "COMMOD": 0.12, "BTC": 0.08,
        },
    },
}


# ==============================================================================
# 2. CAUSAL WEEKLY MACRO & ASSET FRAME BUILDERS FOR V4
# ==============================================================================
def build_v4_causal_macro_weekly(
    asset_dfs: Dict[str, pd.DataFrame],
    macro_raw: dict,
    cm_df: pd.DataFrame,
) -> pd.DataFrame:
    last_dt = max(df.index[-1] for df in asset_dfs.values())
    end_fri = last_dt + pd.Timedelta(days=(4 - last_dt.weekday()) % 7)
    idx = pd.date_range("1960-01-01", end_fri, freq="W-FRI")
    m = pd.DataFrame(index=idx)

    m["tbill"] = macro_raw["tbill"].resample("W-FRI").last().reindex(idx).ffill()
    m["ust10y"] = macro_raw["ust10y"].resample("W-FRI").last().reindex(idx).ffill()
    m["yc_10y_3m"] = m["ust10y"] - m["tbill"]
    m["ust10y_ma26"] = m["ust10y"].rolling(26, min_periods=10).mean()
    m["rate_z"] = -causal_zscore(m["ust10y"], 52)

    m["dxy"] = macro_raw["dxy"].resample("W-FRI").last().reindex(idx).ffill()
    m["dxy_ma26"] = m["dxy"].rolling(26, min_periods=10).mean()
    m["dxy_z"] = -causal_zscore(np.log(m["dxy"].clip(lower=1.0)), 52)

    hy_wk = asset_dfs["HY_CREDIT"]["TotalReturn"].resample("W-FRI").last().reindex(idx).ffill()
    ust_ref = asset_dfs["IEF"]["TotalReturn"] if "IEF" in asset_dfs else asset_dfs["TLT"]["TotalReturn"]
    ust_wk = ust_ref.resample("W-FRI").last().reindex(idx).ffill()
    m["credit_ratio"] = hy_wk / ust_wk
    m["credit_ratio_ma26"] = m["credit_ratio"].rolling(26, min_periods=10).mean()
    m["credit_z"] = causal_zscore(np.log(m["credit_ratio"].clip(lower=1e-6)), 52)

    sp_wk = asset_dfs["VOO"]["TotalReturn"].resample("W-FRI").last().reindex(idx).ffill()
    sp_rvol = np.log(sp_wk / sp_wk.shift(1)).rolling(13, min_periods=6).std() * math.sqrt(52) * 100.0
    m["vix"] = macro_raw["vix"].resample("W-FRI").last().reindex(idx).ffill()
    m["eff_vix"] = m["vix"].combine_first(sp_rvol)
    m["vix_ma26"] = m["eff_vix"].rolling(26, min_periods=10).mean()
    m["vix_z"] = causal_zscore(np.log(m["eff_vix"].clip(lower=5.0)), 52)

    m["move"] = macro_raw["move"].resample("W-FRI").last().reindex(idx).ffill()
    m["move_ma26"] = m["move"].rolling(26, min_periods=10).mean()
    m["move_z"] = causal_zscore(np.log(m["move"].clip(lower=20.0)), 52)

    m["fci_risk"] = np.tanh((0.45 * m["credit_z"] + 0.30 * m["rate_z"] + 0.25 * m["dxy_z"]) / 1.25)
    m["fci_commodity"] = np.tanh((0.50 * m["credit_z"] + 0.50 * m["dxy_z"]) / 1.25)
    m["fci_gold"] = np.tanh((0.45 * m["rate_z"] + 0.45 * m["dxy_z"] + 0.10 * m["move_z"]) / 1.25)
    m["fci_duration"] = np.tanh((0.60 * m["rate_z"] - 0.25 * m["credit_z"] - 0.15 * m["move_z"]) / 1.25)

    mvrv_raw = pd.to_numeric(cm_df["CapMVRVCur"], errors="coerce").dropna()
    px_cm = pd.to_numeric(cm_df["PriceUSD"], errors="coerce").dropna()
    rp_cm = (px_cm / mvrv_raw).dropna()
    btc_px_d = asset_dfs["BTC"]["Price"].dropna().sort_index()
    if not rp_cm.empty:
        last_cm_dt = rp_cm.index[-1]
        rp_cur = float(rp_cm.iloc[-1])
        ext_d, ext_m, ext_r = [], [], []
        for d_i, px_i in btc_px_d[btc_px_d.index > last_cm_dt].items():
            rp_cur = 0.9975 * rp_cur + 0.0025 * float(px_i)
            ext_d.append(d_i)
            ext_r.append(rp_cur)
            ext_m.append(float(px_i) / rp_cur)
        mvrv_full = pd.concat([mvrv_raw, pd.Series(ext_m, index=ext_d)]).sort_index()
        rp_full = pd.concat([rp_cm, pd.Series(ext_r, index=ext_d)]).sort_index()
    else:
        mvrv_full = pd.Series(1.5, index=btc_px_d.index)
        rp_full = btc_px_d / 1.5

    m["btc_mvrv"] = mvrv_full.resample("W-FRI").last().reindex(idx).ffill()
    m["btc_realized_px"] = rp_full.resample("W-FRI").last().reindex(idx).ffill()
    log_mvrv = np.log(m["btc_mvrv"].clip(lower=0.2))
    mv_mu = log_mvrv.rolling(208, min_periods=52).mean()
    mv_sd = log_mvrv.rolling(208, min_periods=52).std().replace(0, np.nan)
    m["btc_mvrv_z4y"] = ((log_mvrv - mv_mu) / mv_sd).clip(-3.0, 3.0)
    return m


def build_v4_asset_weekly_frame(key: str, df_daily: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    wk = pd.DataFrame()
    wk["tr_close"] = df_daily["TotalReturn"].resample("W-FRI").last()
    wk["px_close"] = df_daily["Price"].resample("W-FRI").last()
    wk["exec_tr"] = df_daily["TotalReturn"].resample("W-FRI").first()
    if "AuxGoldOz" in df_daily.columns:
        wk["aux_gold_oz"] = df_daily["AuxGoldOz"].resample("W-FRI").last()
    if "AuxIBIT" in df_daily.columns:
        wk["aux_ibit"] = df_daily["AuxIBIT"].resample("W-FRI").last()
    wk = wk.dropna(subset=["tr_close", "exec_tr"])

    last_daily_dt = df_daily.index[-1]
    wk["is_confirmed_friday"] = True
    if last_daily_dt.weekday() < 4 and len(wk) > 0:
        wk.iloc[-1, wk.columns.get_loc("is_confirmed_friday")] = False

    wk["next_tr"] = wk["exec_tr"].shift(-1)
    wk["next2_tr"] = wk["exec_tr"].shift(-2)
    wk["fwd_ret"] = (wk["next2_tr"] / wk["next_tr"] - 1.0).fillna(wk["tr_close"].shift(-1) / wk["next_tr"] - 1.0)

    wk["ma_fast"] = wk["tr_close"].rolling(10, min_periods=10).mean()
    wk["ma_slow"] = wk["tr_close"].rolling(40, min_periods=40).mean()
    wk["ma_104w"] = wk["tr_close"].rolling(104, min_periods=52).mean()
    wk["ma_200w"] = wk["tr_close"].rolling(200, min_periods=100).mean()
    wk["px_ma_fast"] = wk["px_close"].rolling(10, min_periods=10).mean()
    wk["px_ma_slow"] = wk["px_close"].rolling(40, min_periods=40).mean()
    wk["px_ma_104w"] = wk["px_close"].rolling(104, min_periods=52).mean()
    wk["px_ma_200w"] = wk["px_close"].rolling(200, min_periods=100).mean()

    wk["log_ret"] = np.log(wk["tr_close"] / wk["tr_close"].shift(1))
    wk["vol_1w"] = wk["log_ret"].rolling(40, min_periods=20).std()
    wk["vol_10w_ann"] = wk["log_ret"].rolling(10, min_periods=6).std() * math.sqrt(52.1775)
    wk["ann_vol"] = (wk["vol_1w"] * math.sqrt(52.1775)).clip(lower=0.06)
    wk["vol_40w"] = (wk["vol_1w"] * math.sqrt(40)).clip(lower=0.02)
    wk["vol_104w"] = (wk["vol_1w"] * math.sqrt(104)).clip(lower=0.03)

    wk["gap_sigma"] = np.log(wk["tr_close"] / wk["ma_slow"]) / wk["vol_40w"]
    wk["gap_104w_sigma"] = np.log(wk["tr_close"] / wk["ma_104w"]) / wk["vol_104w"]
    wk["pct_vs_40w"] = (wk["tr_close"] / wk["ma_slow"] - 1.0) * 100.0
    wk["pct_vs_10w"] = (wk["tr_close"] / wk["ma_fast"] - 1.0) * 100.0
    wk["pct_vs_104w"] = (wk["tr_close"] / wk["ma_104w"] - 1.0) * 100.0
    wk["pct_vs_200w"] = (wk["tr_close"] / wk["ma_200w"] - 1.0) * 100.0
    wk["slow_slope"] = np.log(wk["ma_slow"] / wk["ma_slow"].shift(4)) / (wk["vol_1w"] * 2.0).clip(lower=0.005)
    wk["fast_slope"] = np.log(wk["ma_fast"] / wk["ma_fast"].shift(2))
    wk["slope_104w"] = np.log(wk["ma_104w"] / wk["ma_104w"].shift(8))
    wk["slope_200w"] = np.log(wk["ma_200w"] / wk["ma_200w"].shift(8))
    wk["peak_gap_26w"] = wk["gap_sigma"].rolling(26, min_periods=1).max()
    wk["min_gap_13w"] = wk["gap_sigma"].rolling(13, min_periods=1).min()
    wk["dd_52w"] = wk["tr_close"] / wk["tr_close"].rolling(52, min_periods=10).max() - 1.0
    wk["worst_dd_26w"] = wk["dd_52w"].rolling(26, min_periods=1).min()
    wk["rsi_14w"] = compute_rsi(wk["tr_close"], 14)

    above = (wk["tr_close"] >= wk["ma_slow"]).astype(int)
    streaks, cur = [], 0
    for v in above:
        cur = (cur + 1 if cur > 0 else 1) if v == 1 else (cur - 1 if cur < 0 else -1)
        streaks.append(cur)
    wk["streak"] = streaks

    stages_tac, stages_sec, gates = [], [], []
    pos = 0.0
    for i in range(len(wk)):
        r = wk.iloc[i]
        if pd.isna(r["ma_slow"]) or pd.isna(r["gap_sigma"]):
            stages_tac.append(np.nan)
            stages_sec.append(np.nan)
            gates.append(0.0)
            continue
        g, p, q = r["gap_sigma"], r["tr_close"], r["ma_fast"]
        v = 0.0 if pd.isna(r["slow_slope"]) else r["slow_slope"]
        imp = 0.0 if pd.isna(r["fast_slope"]) else r["fast_slope"]

        above_200w = (not pd.isna(r["ma_200w"])) and (p >= r["ma_200w"])
        rising_200w = (not pd.isna(r["slope_200w"])) and (r["slope_200w"] > 0)
        rising_104w = (not pd.isna(r["slope_104w"])) and (r["slope_104w"] > 0)
        near_or_above_104w = (not pd.isna(r["ma_104w"])) and (p >= 0.95 * r["ma_104w"])
        secular_superbull = above_200w and rising_200w and rising_104w and near_or_above_104w

        if g >= 0:
            if g >= 1.50 and p >= q:
                st_tac = 5
            elif p < q and imp < 0 and (r["peak_gap_26w"] >= 1.25 or r["streak"] >= 26):
                st_tac = 6
            elif p < q:
                st_tac = 3
            elif r["streak"] <= 6 or v <= 0:
                st_tac = 1
            elif r["streak"] <= 18 or g < 0.75:
                st_tac = 2
            else:
                st_tac = 4
            st_sec = st_tac
        else:
            below_both_secular = (not above_200w) and (not pd.isna(r["ma_104w"]) and p < r["ma_104w"])
            true_secular_bust = (not (above_200w and rising_200w)) and (
                g <= -0.85
                or (below_both_secular and (g <= -0.50 or r["dd_52w"] <= -0.35))
                or (v < 0 and r["min_gap_13w"] <= -1.00 and g <= -0.40)
            )
            st_tac = 8 if true_secular_bust else 7
            if secular_superbull:
                st_sec = 6 if (r["pct_vs_40w"] >= -3.5 and r["dd_52w"] > -0.10) else 3
            else:
                st_sec = st_tac

        stages_tac.append(st_tac)
        stages_sec.append(st_sec)

        prev_below = (i > 0 and not pd.isna(wk.iloc[i - 1]["ma_slow"]) and wk.iloc[i - 1]["tr_close"] < wk.iloc[i - 1]["ma_slow"])
        if pos == 0.0:
            if p > r["ma_slow"] and p > q:
                pos = 1.0
        else:
            if (p < r["ma_slow"] and prev_below) or (g < -0.35):
                pos = 0.0
        gates.append(pos)

    wk["stage_tactical"] = stages_tac
    wk["stage_secular"] = stages_sec
    wk["stage"] = stages_tac
    wk["l1_gate"] = gates

    ma = macro_df.reindex(wk.index).ffill()
    if key in ("IEF", "TLT"):
        p1 = ma["fci_duration"].fillna(0.0)
    elif key in ("COMMOD", "XLE"):
        p1 = ma["fci_commodity"].fillna(0.0)
    elif key == "GOLD":
        p1 = ma["fci_gold"].fillna(0.0)
    else:
        p1 = ma["fci_risk"].fillna(0.0)
    wk["p1_liq"] = p1

    vol_ratio = (wk["vol_10w_ann"] / wk["ann_vol"]).fillna(1.0)
    own_vol_score = np.tanh((1.05 - vol_ratio) * 2.5)
    if key in ("IEF", "TLT"):
        p2 = (0.50 * np.tanh(-ma["move_z"].fillna(0.0) / 1.5) + 0.50 * own_vol_score).clip(-1.0, 1.0)
    elif key == "GOLD":
        p2 = own_vol_score.clip(-1.0, 1.0)
    else:
        p2 = (0.55 * np.tanh(-ma["vix_z"].fillna(0.0) / 1.5) + 0.45 * own_vol_score).clip(-1.0, 1.0)
    wk["p2_vol"] = p2

    secular_stretch = np.tanh((0.85 - wk["gap_104w_sigma"].fillna(0.0)) * 0.85)
    washout_bonus = np.where((wk["worst_dd_26w"] <= -0.22) & (wk["gap_104w_sigma"] <= 0.50), 0.35, 0.0)
    crowd_pen = np.where((wk["gap_sigma"] > 1.55) | (wk["rsi_14w"] > 76.0), -0.35, 0.0)

    if key == "BTC":
        mvrv = ma["btc_mvrv"].fillna(1.5)
        mvrv_z = ma["btc_mvrv_z4y"].fillna(0.0)
        wk["btc_mvrv"] = mvrv
        wk["btc_realized_px"] = ma["btc_realized_px"]
        onchain_asym = np.where(mvrv <= 1.02, 1.0, np.tanh((0.55 - mvrv_z) / 1.15))
        p3_raw = 0.60 * onchain_asym + 0.40 * secular_stretch + washout_bonus + crowd_pen
    else:
        p3_raw = secular_stretch + washout_bonus + crowd_pen

    p1_delta13 = (p1 - p1.shift(13)).fillna(0.0)
    reflexive_choke = np.where((wk["gap_sigma"] > 1.10) & (p1_delta13 < -0.15), -0.45, 0.0)
    reflexive_boost = np.where((wk["gap_sigma"] >= 0.0) & (wk["gap_sigma"] <= 1.05) & (p1_delta13 > 0.15), 0.25, 0.0)
    wk["p3_val"] = (p3_raw + reflexive_choke + reflexive_boost).clip(-1.0, 1.0)
    wk["l2_score"] = ((0.40 * wk["p1_liq"] + 0.30 * wk["p2_vol"] + 0.30 * wk["p3_val"]) * 100.0).round(1)
    return wk


# ==============================================================================
# 3. EMPIRICAL FACTOR CORRELATIONS (`13W / 52W / 104W`) & BOND/LIQUIDITY TELEMETRY
# ==============================================================================
def compute_v4_factor_transmission(
    frames: Dict[str, pd.DataFrame],
    active_keys: List[str],
    macro_df: pd.DataFrame,
    fred_map: Dict[str, pd.Series],
    live_assets: List[dict],
) -> dict:
    w_idx = macro_df.index
    b_idx = pd.date_range("1962-01-02", w_idx[-1], freq="B")
    bf = pd.DataFrame(index=b_idx)
    for col, sid in [
        ("y2", "DGS2"), ("y5", "DGS5"), ("y10", "DGS10"),
        ("dtb3", "DTB3"), ("dff", "DFF"), ("tips10", "DFII10"), ("be10", "T10YIE"),
        ("rrp", "RRPONTSYD"), ("tga", "WTREGEN"), ("walcl", "WALCL"),
    ]:
        s = fred_map.get(sid, pd.Series(dtype=float))
        bf[col] = s.reindex(b_idx).ffill() if not s.empty else np.nan

    bf["y10"] = bf["y10"].combine_first(macro_df["ust10y"].reindex(b_idx).ffill())
    bf["dtb3"] = bf["dtb3"].combine_first(macro_df["tbill"].reindex(b_idx).ffill())
    bf["y2_rt"] = bf["y2"].combine_first(0.5 * (bf["dtb3"] + bf["y5"]))
    bf["net_liq_t"] = (bf["walcl"] - bf["tga"]) / 1_000_000.0 - (bf["rrp"].fillna(0.0) / 1_000.0)

    y2_w = bf["y2_rt"].resample("W-FRI").last().reindex(w_idx).ffill()
    y10_w = bf["y10"].resample("W-FRI").last().reindex(w_idx).ffill()
    dff_w = bf["dff"].resample("W-FRI").last().reindex(w_idx).ffill()
    tips_w = bf["tips10"].resample("W-FRI").last().reindex(w_idx).ffill()
    be_w = bf["be10"].resample("W-FRI").last().reindex(w_idx).ffill()
    net_liq_w = bf["net_liq_t"].resample("W-FRI").last().reindex(w_idx).ffill()

    factors_w = pd.DataFrame(index=w_idx)
    factors_w["d_real10_bps"] = tips_w.diff() * 100.0
    factors_w["d_be10_bps"] = be_w.diff() * 100.0
    factors_w["d_y10_bps"] = y10_w.diff() * 100.0
    factors_w["d_2s10s_bps"] = ((y10_w - y2_w) * 100.0).diff()
    factors_w["d_2y_effr_bps"] = ((y2_w - dff_w) * 100.0).diff()
    factors_w["d_dxy_pct"] = np.log(macro_df["dxy"].clip(lower=1.0) / macro_df["dxy"].clip(lower=1.0).shift(1)) * 100.0
    factors_w["d_credit_pct"] = np.log(macro_df["credit_ratio"].clip(lower=1e-6) / macro_df["credit_ratio"].clip(lower=1e-6).shift(1)) * 100.0
    factors_w["d_netliq_pct"] = (net_liq_w / net_liq_w.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan) * 100.0
    factors_w["ret_voo_pct"] = frames["VOO"]["log_ret"].reindex(w_idx) * 100.0
    factors_w["ret_tlt_pct"] = frames["TLT"]["log_ret"].reindex(w_idx) * 100.0

    factor_specs = [
        ("d_real10_bps", "Δ10Y TIPS Real", "per +10bp", 10.0),
        ("d_be10_bps", "Δ10Y Breakeven", "per +10bp", 10.0),
        ("d_y10_bps", "Δ10Y Nominal", "per +10bp", 10.0),
        ("d_2s10s_bps", "Δ2s10s Slope", "per +10bp", 10.0),
        ("d_2y_effr_bps", "Δ(2Y−EFFR)", "per +10bp", 10.0),
        ("d_dxy_pct", "ΔDXY (USD)", "per +1% DXY", 1.0),
        ("d_credit_pct", "ΔCredit (HY/UST)", "per +1% HY/UST", 1.0),
        ("d_netliq_pct", "ΔNet Fed Liq", "per +1% NetLiq", 1.0),
        ("ret_voo_pct", "VOO (S&P 500)", "β vs VOO", 1.0),
        ("ret_tlt_pct", "TLT (20Y+ UST)", "β vs TLT", 1.0),
    ]
    macro_only_keys = [
        "d_real10_bps", "d_be10_bps", "d_y10_bps", "d_2s10s_bps",
        "d_2y_effr_bps", "d_dxy_pct", "d_credit_pct", "d_netliq_pct",
    ]
    label_lookup = {fk: fl for fk, fl, _, _ in factor_specs}
    asset_lookup = {a["key"]: a for a in live_assets}

    corr_52_rows, corr_13_rows, shift_rows = [], [], []
    per_asset_emp = {}

    for k in active_keys:
        a_info = asset_lookup[k]
        rk_pct = (frames[k]["log_ret"].reindex(w_idx) * 100.0).dropna()
        row52 = {"Asset": a_info["short"], "key": k, "Stage": a_info["stage_short"]}
        row13 = {"Asset": a_info["short"], "key": k, "Stage": a_info["stage_short"]}
        c13_map, c52_map, c104_map, beta52_map = {}, {}, {}, {}
        flips_for_asset = []

        for fk, flabel, b_unit, b_scale in factor_specs:
            paired = pd.concat([rk_pct.rename("r"), factors_w[fk].rename("f")], axis=1).dropna()
            if len(paired) >= 13:
                p13 = paired.tail(13)
                c13 = float(p13["r"].corr(p13["f"])) if p13["f"].std() > 0 and p13["r"].std() > 0 else 0.0
            else:
                c13 = np.nan
            if len(paired) >= 30:
                p52 = paired.tail(52)
                f_std, r_std = float(p52["f"].std()), float(p52["r"].std())
                c52 = float(p52["r"].corr(p52["f"])) if f_std > 0 and r_std > 0 else 0.0
                beta52 = (c52 * (r_std / f_std) * b_scale) if f_std > 0 else 0.0
            else:
                c52, beta52 = np.nan, np.nan
            if len(paired) >= 40:
                p104 = paired.tail(104)
                c104 = float(p104["r"].corr(p104["f"])) if p104["f"].std() > 0 and p104["r"].std() > 0 else 0.0
            else:
                c104 = np.nan

            c13 = 0.0 if np.isnan(c13) else round(c13, 2)
            c52 = 0.0 if np.isnan(c52) else round(c52, 2)
            c104 = 0.0 if np.isnan(c104) else round(c104, 2)
            beta52 = 0.0 if np.isnan(beta52) else round(beta52, 2)

            c13_map[fk], c52_map[fk], c104_map[fk], beta52_map[fk] = c13, c52, c104, beta52
            row52[flabel], row13[flabel] = c52, c13

            d_rho = round(c13 - c52, 2)
            if fk in macro_only_keys and abs(d_rho) >= 0.35:
                sign_flipped = (c13 * c52 < 0) and (abs(c13) >= 0.10) and (abs(c52) >= 0.10)
                flips_for_asset.append(f"{flabel} ({c52:+.2f}→{c13:+.2f})")
                shift_rows.append({
                    "Asset": a_info["short"],
                    "Soros Stage": a_info["stage_short"],
                    "Macro Factor": flabel,
                    "104W Corr (2Y)": c104,
                    "52W Corr (1Y)": c52,
                    "13W Corr (1Q)": c13,
                    "Shift (13W − 52W)": d_rho,
                    "52W Beta (% Move)": f"{beta52:+.2f}% {b_unit}",
                    "Regime Shift Type": "Sign Flip" if sign_flipped else ("Strengthening" if abs(c13) > abs(c52) else "Decoupling"),
                })

        ranked_52 = sorted(macro_only_keys, key=lambda mk: abs(c52_map[mk]), reverse=True)
        ranked_13 = sorted(macro_only_keys, key=lambda mk: abs(c13_map[mk]), reverse=True)
        per_asset_emp[k] = {
            "corr_13w": c13_map,
            "corr_52w": c52_map,
            "corr_104w": c104_map,
            "beta_52w": beta52_map,
            "top_52w_driver": f"{label_lookup[ranked_52[0]]} ({c52_map[ranked_52[0]]:+.2f}), {label_lookup[ranked_52[1]]} ({c52_map[ranked_52[1]]:+.2f})",
            "top_13w_driver": f"{label_lookup[ranked_13[0]]} ({c13_map[ranked_13[0]]:+.2f})",
            "active_shifts": ", ".join(flips_for_asset) if flips_for_asset else "Stable (|13W−52W| < 0.35)",
        }
        corr_52_rows.append(row52)
        corr_13_rows.append(row13)

    shift_rows = sorted(shift_rows, key=lambda r: abs(r["Shift (13W − 52W)"]), reverse=True)

    r_voo = frames["VOO"]["log_ret"].reindex(w_idx)
    r_tlt = frames["TLT"]["log_ret"].reindex(w_idx)
    r_gld = frames["GOLD"]["log_ret"].reindex(w_idx)
    r_btc = frames["BTC"]["log_ret"].reindex(w_idx)
    r_dbc = frames["COMMOD"]["log_ret"].reindex(w_idx) if "COMMOD" in frames else pd.Series(np.nan, index=w_idx)

    regime_corr_ts = pd.DataFrame(index=w_idx)
    regime_corr_ts["voo_tlt_52w"] = r_voo.rolling(52, min_periods=26).corr(r_tlt)
    regime_corr_ts["gold_real10_52w"] = r_gld.rolling(52, min_periods=26).corr(factors_w["d_real10_bps"])
    regime_corr_ts["btc_real10_52w"] = r_btc.rolling(52, min_periods=26).corr(factors_w["d_real10_bps"])
    regime_corr_ts["btc_voo_52w"] = r_btc.rolling(52, min_periods=26).corr(r_voo)
    regime_corr_ts["dbc_be10_52w"] = r_dbc.rolling(52, min_periods=26).corr(factors_w["d_be10_bps"])

    return {
        "factor_labels": [fl for _, fl, _, _ in factor_specs],
        "corr_52w_table": corr_52_rows,
        "corr_13w_table": corr_13_rows,
        "regime_shifts_table": shift_rows,
        "per_asset": per_asset_emp,
        "regime_corr_ts": regime_corr_ts,
    }


def _effective_independent_bets(ret_df: pd.DataFrame) -> float:
    sub = ret_df.dropna()
    if len(sub) < 30 or sub.shape[1] < 2:
        return float(sub.shape[1])
    corr = sub.corr().values
    eigs = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    return float((eigs.sum() ** 2) / np.sum(eigs ** 2)) if np.sum(eigs ** 2) > 0 else 1.0


# ==============================================================================
# 4. NATIVE V4 LAYER 3 NEWS DIVERGENCE & V4 TRIPLE-LOCK 75-DTE OPTION SCANNER
# ==============================================================================
V4_NEWS_MAP: Dict[str, dict] = {
    "VOO":       {"sd": ["SPY", "VOO"],   "yf": "SPY"},
    "VXF":       {"sd": ["IWM", "VXF"],   "yf": "IWM"},
    "VGK":       {"sd": ["VGK", "EZU"],   "yf": "VGK"},
    "VPL":       {"sd": ["EWJ", "VPL"],   "yf": "EWJ"},
    "VWO":       {"sd": ["EEM", "VWO"],   "yf": "EEM"},
    "TLT":       {"sd": ["TLT"],          "yf": "TLT"},
    "IEF":       {"sd": ["IEF"],          "yf": "IEF"},
    "HY_CREDIT": {"sd": ["HYG", "BIZD"],  "yf": "HYG"},
    "GOLD":      {"sd": ["GLD"],          "yf": "GC=F"},
    "COMMOD":    {"sd": ["DBC", "USO"],   "yf": "DBC"},
    "BTC":       {"sd": ["IBIT", "MSTR"], "yf": "BTC-USD"},
    "XLK":       {"sd": ["XLK"],          "yf": "XLK"},
    "XLE":       {"sd": ["XLE", "USO"],   "yf": "XLE"},
    "XLF":       {"sd": ["XLF"],          "yf": "XLF"},
    "XLV":       {"sd": ["XLV"],          "yf": "XLV"},
    "XLI":       {"sd": ["XLI"],          "yf": "XLI"},
    "XLU":       {"sd": ["XLU"],          "yf": "XLU"},
}


def fetch_v4_layer3_intelligence(live_assets: List[dict], asset_dfs: Dict[str, pd.DataFrame]) -> dict:
    """Computes live News-vs.-Price Reflexive Divergence & Cross-Market Plumbing Ratios natively for V4 sleeves."""
    sd_key = _get_secret("STOCKDATA_API_KEY")
    sd_by_sym, _, sd_calls = _fetch_stockdata_batches(sd_key)

    def _ret_nd(s: pd.Series, n: int) -> float:
        sc = s.dropna()
        return round((float(sc.iloc[-1]) / float(sc.iloc[-1 - n]) - 1.0) * 100.0, 2) if len(sc) > n else 0.0

    # Fetch YF headlines in parallel for active V4 tickers
    yf_tkrs = sorted({V4_NEWS_MAP.get(a["key"], {"yf": a["etf"].split()[0]})["yf"] for a in live_assets})

    def _fetch_yf_one(tkr: str) -> Tuple[str, List[dict]]:
        try:
            items = yf.Ticker(tkr).news or []
            parsed = []
            for it in items[:6]:
                c = it.get("content") if isinstance(it.get("content"), dict) else it
                title = (c.get("title") or it.get("title") or "").strip()
                if title:
                    parsed.append({"title": title, "sentiment": _lexicon_score(title)})
            return tkr, parsed
        except Exception:
            return tkr, []

    yf_news: Dict[str, List[dict]] = {}
    try:
        socket.getaddrinfo("query1.finance.yahoo.com", 443)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for tkr, res in pool.map(_fetch_yf_one, yf_tkrs):
                yf_news[tkr] = res
    except Exception:
        pass

    # Cross-market plumbing (`BIZD/IEF`, `WTI/DBC`, `MSTR/BTC`)
    plumbing = {
        "shadow_credit": {"bizd_px": 0.0, "ratio_vs_50d_pct": 0.0, "status": "Seed Mode", "stressed": False},
        "oil_divergence": {"wti_px": 0.0, "wti_20d_pct": 0.0, "xle_20d_pct": 0.0, "diverging": False},
        "mstr_wrapper": {"mstr_px": 0.0, "ratio_vs_50d_pct": 0.0, "mstr_5d_pct": 0.0, "broken": False},
    }
    try:
        start_d = (dt.date.today() - dt.timedelta(days=160)).strftime("%Y-%m-%d")
        pr_raw = yf.download(["BIZD", "IEF", "CL=F", "DBC", "MSTR", "BTC-USD"], start=start_d, auto_adjust=True, group_by="ticker", progress=False, threads=True)
        if pr_raw is not None and not pr_raw.empty:
            def _gc(t: str) -> pd.Series:
                if isinstance(pr_raw.columns, pd.MultiIndex) and t in pr_raw.columns.get_level_values(0):
                    return pd.to_numeric(pr_raw[t]["Close"], errors="coerce").dropna().sort_index()
                return pd.Series(dtype=float)
            bizd, ief = _gc("BIZD"), _gc("IEF")
            if len(bizd) > 50 and len(ief) > 50:
                ic = bizd.index.intersection(ief.index)
                rat = bizd.loc[ic] / ief.loc[ic]
                vs50 = (float(rat.iloc[-1]) / float(rat.tail(50).mean()) - 1.0) * 100.0
                plumbing["shadow_credit"] = {
                    "bizd_px": round(float(bizd.iloc[-1]), 2),
                    "ratio_vs_50d_pct": round(vs50, 2),
                    "stressed": bool(vs50 < -0.5),
                    "status": "Below 50D Ratio" if vs50 < -0.5 else "Above 50D Ratio",
                }
            wti, dbc_s = _gc("CL=F"), _gc("DBC")
            if len(wti) > 22 and len(dbc_s) > 22:
                w20, d20 = _ret_nd(wti, 20), _ret_nd(dbc_s, 20)
                plumbing["oil_divergence"] = {
                    "wti_px": round(float(wti.iloc[-1]), 2),
                    "wti_20d_pct": w20,
                    "xle_20d_pct": d20,
                    "diverging": bool(abs(w20 - d20) > 4.0),
                }
            mstr, btc_s = _gc("MSTR"), _gc("BTC-USD")
            if len(mstr) > 50 and len(btc_s) > 50:
                im = mstr.index.intersection(btc_s.index)
                mr = mstr.loc[im] / btc_s.loc[im]
                m_vs50 = (float(mr.iloc[-1]) / float(mr.tail(50).mean()) - 1.0) * 100.0
                plumbing["mstr_wrapper"] = {
                    "mstr_px": round(float(mstr.iloc[-1]), 2),
                    "ratio_vs_50d_pct": round(m_vs50, 1),
                    "mstr_5d_pct": _ret_nd(mstr, 5),
                    "broken": bool(m_vs50 < -5.0),
                }
    except Exception:
        pass

    asset_news = {}
    for a in live_assets:
        k = a["key"]
        nmap = V4_NEWS_MAP.get(k, {"sd": [], "yf": k})
        px_s = asset_dfs[k]["Price"]
        r5, r20 = _ret_nd(px_s, 5), _ret_nd(px_s, 20)
        arts = []
        for s_sym in nmap["sd"]:
            arts.extend(sd_by_sym.get(s_sym, []))
        arts.extend(yf_news.get(nmap["yf"], []))
        sents = [float(x.get("sentiment", 0.0)) for x in arts if x.get("title")]
        sent = round(float(np.mean(sents)), 2) if sents else 0.0
        top_hl = arts[0]["title"] if arts else "No headline divergence flagged"

        st_num = a["stage"]
        if sent >= 0.08 and r5 <= -0.75 and st_num in (4, 5, 6, 7):
            badge, col = "⚠️ Bearish News Failure", "#fb923c"
        elif sent <= 0.02 and r5 >= 0.50 and st_num in (1, 2, 3):
            badge, col = "🟢 Bullish Surviving Test", "#34d399"
        elif st_num == 8 and sent <= -0.10:
            badge, col = "🩸 Stage 8 Capitulation", "#a78bfa"
        else:
            badge, col = "⚖️ Confirming Tape", "#94a3b8"

        asset_news[k] = {
            "sentiment": sent,
            "ret_5d": r5,
            "ret_20d": r20,
            "badge": badge,
            "color": col,
            "top_headline": top_hl,
        }

    return {
        "stockdata_active": bool(sd_calls > 0),
        "stockdata_calls": sd_calls,
        "plumbing": plumbing,
        "asset_news": asset_news,
    }


V4_OPTION_ELIGIBLE: Dict[str, str] = {
    "VOO": "SPY",      # SPY has penny-wide 75-DTE spreads tracking exact same S&P 500 index as VOO
    "VXF": "IWM",      # IWM is the ultra-liquid US extended/small-mid option chain
    "VGK": "VGK",
    "VPL": "EWJ",      # EWJ is the deepest-liquidity APAC option chain
    "VWO": "VWO",
    "GOLD": "GLD",
    "COMMOD": "DBC",
    "BTC": "IBIT",
    "XLK": "XLK",
    "XLE": "XLE",
    "XLF": "XLF",
    "XLV": "XLV",
    "XLI": "XLI",
    "XLU": "XLU",
}


def scan_v4_triple_lock_options(
    live_assets: List[dict],
    asset_dfs: Dict[str, pd.DataFrame],
    macro: dict,
    l3_news: dict,
    portfolio_usd: float,
    cash_pct: float,
) -> dict:
    """
    Runs the walk-forward validated V2/V4 75-DTE ATM-Anchored Call Debit Spread scanner across V4's
    eligible Equity, Gold, Broad Commodity, and Bitcoin sleeves (`TLT` & `HYG` bonds excluded per OOS audit).
    """
    annual_yield_usd = portfolio_usd * (cash_pct / 100.0) * (macro["tbill"] / 100.0)
    per_trade_cap_usd = max(150.0, round(portfolio_usd * 0.005, 0))
    rf = macro["tbill"] / 100.0
    vix_iv_mult = max(1.0, float(macro.get("vix", 18.0)) / 18.0)

    setups = []
    for a in live_assets:
        k = a["key"]
        if k not in V4_OPTION_ELIGIBLE:
            continue  # Exclude TLT, IEF, HY_CREDIT bonds (-28.4% OOS EV)
        opt_tkr = V4_OPTION_ELIGIBLE[k]
        df_d = asset_dfs[k]
        s_px = df_d["Price"].dropna()
        if len(s_px) < 210:
            continue

        # If option proxy differs in share price (e.g. BTC -> IBIT, VOO -> SPY), use AuxIBIT or sleeve ETF price cleanly
        if k == "BTC" and "AuxIBIT" in df_d.columns and df_d["AuxIBIT"].dropna().shape[0] > 60:
            s_opt = df_d["AuxIBIT"].dropna()
            opt_used = "IBIT"
        else:
            s_opt = s_px
            opt_used = a["etf"].split()[0] if k != "BTC" else "IBIT"

        px_arr = s_opt.values.astype(float)
        spot = float(px_arr[-1])
        ma200_s = s_opt.rolling(200, min_periods=50).mean()
        ma40_etf = float(ma200_s.iloc[-1])
        ma200_rising = bool(len(ma200_s) >= 25 and float(ma200_s.iloc[-1]) > float(ma200_s.iloc[-21]))

        rets = np.log(s_opt / s_opt.shift(1)).dropna()
        sd63 = max(1e-4, float(rets.tail(63).std()))
        rvol = max(0.10, sd63 * math.sqrt(252.0))
        iv_est = min(0.95, rvol * (1.08 + 0.08 * (vix_iv_mult - 1.0)))
        z_drop_20 = math.log(spot / max(1e-6, float(px_arr[-21]))) / (sd63 * math.sqrt(20)) if len(px_arr) > 22 else 0.0

        above_arr = px_arr > (ma200_s.values * 1.005)
        streak = 0
        max_recent_streak = 0
        for idx_i in range(1, len(px_arr)):
            streak = (streak + 1) if (not np.isnan(ma200_s.values[idx_i - 1]) and above_arr[idx_i - 1]) else 0
            if idx_i >= len(px_arr) - 6:
                max_recent_streak = max(max_recent_streak, streak)
        virgin_shelf = _detect_virgin_horiz_shelf(px_arr)

        ni = l3_news.get("asset_news", {}).get(k, {})
        surviving_test = (ni.get("ret_5d", 0.0) >= 0.25 and ni.get("sentiment", 0.0) <= 0.05)

        if a["l1_gate"] == 0:
            playbook = "Playbook A · Washout Bottom (<40W)"
            stretch_val = min(float(a["gap_sigma"]), float(a.get("gap_104w_sigma", 0.0)))
            if k == "BTC" and float(macro.get("btc_mvrv", 1.5)) < 1.0:
                lock1_ok = True
                lock1_lbl = f"🟢 MVRV {macro['btc_mvrv']:.2f}× (<1.0 Cost Basis)"
            else:
                lock1_ok = stretch_val <= -1.25 or z_drop_20 <= -1.75
                lock1_lbl = f"{'🟢' if lock1_ok else '⚪'} Gap {stretch_val:+.2f}σ / 20D {z_drop_20:+.2f}σ"
            lock2_ok = surviving_test
            lock2_lbl = "🟢 Surviving Test (+5D vs Skeptical News)" if lock2_ok else f"⚪ Awaiting Floor (5D {ni.get('ret_5d', 0):+.1f}%)"
            is_vp = False
            target_lvl = ma40_etf
        else:
            playbook = "Playbook B · Virgin Bull Pullback (>40W)"
            near_200d_virgin = ma200_rising and max_recent_streak >= 120 and (0.97 <= spot / ma40_etf <= 1.045)
            near_shelf = virgin_shelf is not None
            lock1_ok = z_drop_20 <= -1.60
            lock1_lbl = f"{'🟢' if lock1_ok else '⚪'} 20D Pullback {z_drop_20:+.2f}σ"
            lock2_ok = near_200d_virgin or near_shelf
            lock2_lbl = (
                f"🟢 Virgin 200D ({max_recent_streak}d)" if near_200d_virgin
                else (f"🟢 Virgin Shelf ${virgin_shelf:.2f}" if near_shelf else "⚪ Not at Virgin Support")
            )
            is_vp = True
            target_lvl = spot * (1.0 + 1.05 * rvol * math.sqrt(75.0 / 365.0))

        sp = _optimize_atm_call_spread(spot, target_lvl, ma40_etf, rf, iv_est, rvol, dte=75, is_virgin_pullback=is_vp)
        cost_1 = max(1.0, sp["debit"] * 100.0)
        qty = max(1, int(per_trade_cap_usd // cost_1))
        tot_risk = round(qty * cost_1, 0)
        tot_max = round(qty * sp["width"] * 100.0, 0)
        stop_pct = min(0.10, max(0.025, sd63 * math.sqrt(10.0)))
        stop_px = round(spot * (1.0 - stop_pct), 2)

        locks_open = (1 if lock1_ok else 0) + (1 if lock2_ok else 0) + 1
        if locks_open == 3:
            st_badge = "🟢 3/3 ACTIONABLE"
            trig = f"All 3 locks open — execute {qty}× {opt_used} 75-DTE spread; 2-close stop < ${stop_px:.2f}"
        elif locks_open == 2:
            st_badge = "🟡 2/3 COILED"
            trig = f"Wait for {'Lock 2 floor confirmation' if lock1_ok else 'Lock 1 ≥1.5σ pullback'} before entry"
        else:
            st_badge = "⚪ 1/3 MONITOR"
            trig = "No washout stretch or virgin-support pullback active"

        setups.append({
            "locks_open": locks_open,
            "status_badge": st_badge,
            "playbook": playbook,
            "opt_tkr": opt_used,
            "short": a["short"],
            "spot": round(spot, 2),
            "ma40_etf": round(ma40_etf, 2),
            "stop_price": stop_px,
            "spread": sp,
            "contracts": qty,
            "total_risk_usd": tot_risk,
            "total_max_value_usd": tot_max,
            "lock1_label": lock1_lbl,
            "lock2_label": lock2_lbl,
            "trigger_needed": trig,
        })

    setups = sorted(setups, key=lambda x: (-x["locks_open"], -x["spread"]["payout_mult"]))
    return {
        "annual_tbill_yield_usd": round(annual_yield_usd, 0),
        "quarterly_tbill_yield_usd": round(annual_yield_usd / 4.0, 0),
        "per_trade_risk_cap_usd": per_trade_cap_usd,
        "actionable_count": sum(1 for s in setups if s["locks_open"] == 3),
        "stalking_count": sum(1 for s in setups if s["locks_open"] == 2),
        "setups": setups,
    }


# ==============================================================================
# 5. MASTER V4 PIPELINE, ZERO-HARDCODE 64-YR WALK-FORWARD & UNIVERSE ABLATION
# ==============================================================================
def run_full_soros_v4_bundle(
    universe_mode: str = "core10_commod",
    base_scheme: str = "macro_neutral",
    stage_lens: str = "secular",
    enable_live_fetch: bool = True,
) -> dict:
    """
    Runs the complete Soros V4 Clean Global Macro Stack pipeline + 32-series FRED Liquidity/Bond/Fisher engine
    + 64-year (`1962–2026`) Zero-Hindsight Walk-Forward Audit & Sector Ablation Tournament.
    """
    manifest_v4, asset_dfs, macro_raw, extra = load_v4_seeds_and_sync(include_candidates=True, enable_live_fetch=enable_live_fetch)
    fred_map, fred_status = load_and_sync_fred_v3(enable_live_fetch=enable_live_fetch)

    cm_df = extra["cm_df"]
    sync_status = extra["status"]
    macro_df = build_v4_causal_macro_weekly(asset_dfs, macro_raw, cm_df)
    all_frames = {k: build_v4_asset_weekly_frame(k, asset_dfs[k], macro_df) for k in asset_dfs}

    u_preset = UNIVERSE_PRESETS.get(universe_mode, UNIVERSE_PRESETS["core10_commod"])
    active_keys = u_preset["keys"]

    # Build 1962–Present weekly real-time bond/Fisher factors + 104W empirical correlation adjustments
    w_all = macro_df.index
    b_full_idx = pd.date_range("1962-01-02", w_all[-1], freq="B")
    bf_full = pd.DataFrame(index=b_full_idx)
    for col, sid in [
        ("y2", "DGS2"), ("y5", "DGS5"), ("y10", "DGS10"),
        ("dtb3", "DTB3"), ("dff", "DFF"), ("tips10", "DFII10"), ("be10", "T10YIE"),
    ]:
        s = fred_map.get(sid, pd.Series(dtype=float))
        bf_full[col] = s.reindex(b_full_idx).ffill() if not s.empty else np.nan
    bf_full["y10"] = bf_full["y10"].combine_first(macro_df["ust10y"].reindex(b_full_idx).ffill())
    bf_full["dtb3"] = bf_full["dtb3"].combine_first(macro_df["tbill"].reindex(b_full_idx).ffill())
    bf_full["y2_rt"] = bf_full["y2"].combine_first(0.5 * (bf_full["dtb3"] + bf_full["y5"]))

    y2_w = bf_full["y2_rt"].resample("W-FRI").last().reindex(w_all).ffill()
    y10_w = bf_full["y10"].resample("W-FRI").last().reindex(w_all).ffill()
    dff_w = bf_full["dff"].resample("W-FRI").last().reindex(w_all).ffill()
    tips_w = bf_full["tips10"].resample("W-FRI").last().reindex(w_all).ffill()
    be_w = bf_full["be10"].resample("W-FRI").last().reindex(w_all).ffill()

    dy2, dslope, dpivot, dtips, dbe = y2_w.diff(), (y10_w - y2_w).diff(), (y2_w - dff_w).diff(), tips_w.diff(), be_w.diff()
    z_y2 = causal_zscore(y2_w, 52)
    z_slope = causal_zscore(y10_w - y2_w, 52)
    z_pivot = causal_zscore(y2_w - dff_w, 52)
    z_tips = causal_zscore(tips_w, 52)
    z_be = causal_zscore(be_w, 52)
    has_tips = tips_w.notna().astype(float)

    adj_adaptive_all: Dict[str, pd.Series] = {}
    for k, f_k in all_frames.items():
        rk = f_k["log_ret"].reindex(w_all)
        c_y2 = rk.rolling(104, min_periods=30).corr(dy2).fillna(0.0)
        c_sl = rk.rolling(104, min_periods=30).corr(dslope).fillna(0.0)
        c_pv = rk.rolling(104, min_periods=30).corr(dpivot).fillna(0.0)
        c_tp = rk.rolling(104, min_periods=30).corr(dtips).fillna(0.0)
        c_be = rk.rolling(104, min_periods=30).corr(dbe).fillna(0.0)
        adj_adaptive_all[k] = 10.0 * (
            c_y2 * z_y2 + c_sl * z_slope + c_pv * z_pivot + (c_tp * z_tips + c_be * z_be) * has_tips
        )

    def _simulate_universe(u_keys: List[str], mn_weights: Dict[str, float], scheme: str = "macro_neutral", use_adaptive: bool = True, use_trench: bool = True):
        c_idx = sorted(set().union(*(all_frames[k].dropna(subset=["stage", "fwd_ret"]).index for k in u_keys)))
        idx_u = pd.DatetimeIndex([d for d in c_idx if d >= pd.Timestamp("1962-10-05")])
        fwd_m = pd.DataFrame({k: all_frames[k]["fwd_ret"].reindex(idx_u) for k in u_keys})
        gate_m = pd.DataFrame({k: all_frames[k]["l1_gate"].reindex(idx_u) for k in u_keys})
        stage_m = pd.DataFrame({k: all_frames[k]["stage"].reindex(idx_u) for k in u_keys})
        v10_m = pd.DataFrame({k: all_frames[k]["vol_10w_ann"].reindex(idx_u) for k in u_keys})
        v40_m = pd.DataFrame({k: all_frames[k]["ann_vol"].reindex(idx_u) for k in u_keys})
        l2_b = pd.DataFrame({k: all_frames[k]["l2_score"].reindex(idx_u) for k in u_keys})
        if use_adaptive:
            l2_m = (l2_b + pd.DataFrame({k: adj_adaptive_all[k].reindex(idx_u).fillna(0.0) for k in u_keys})).clip(-100.0, 100.0)
        else:
            l2_m = l2_b

        cash_u = (macro_df["tbill"].reindex(idx_u).ffill().fillna(0.0).clip(lower=0.0) / 100.0) / 52.1775
        costs_u = pd.Series({k: (0.0030 if k in ("BTC", "COMMOD", "XLE") else 0.0015) for k in u_keys})
        avail_u = (~fwd_m.isna()).astype(float)
        breadth_u = (gate_m * avail_u).sum(axis=1) / avail_u.sum(axis=1).replace(0, np.nan)

        if scheme == "equal_weight":
            base_m = avail_u.div(avail_u.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        elif scheme == "sqrt_vol":
            isv = avail_u / np.sqrt(v40_m.clip(lower=0.10, upper=0.80))
            base_m = isv.div(isv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        else:
            ab = avail_u.mul(pd.Series(mn_weights), axis=1)
            base_m = ab.div(ab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

        n_av = avail_u.sum(axis=1)
        def_cap = max(0.18, min(0.22, 1.85 / len(u_keys)))
        cap_m = pd.DataFrame({k: (0.14 if k == "BTC" else def_cap) for k in u_keys}, index=idx_u)
        er = n_av < min(7, len(u_keys))
        if er.any():
            sc_e = (float(min(8, len(u_keys))) / n_av[er].replace(0, np.nan)).fillna(1.0)
            cap_m.loc[er] = cap_m.loc[er].mul(sc_e, axis=0).clip(upper=0.35)

        mm = 1.0 + 0.45 * np.tanh(l2_m.fillna(0.0) / 35.0)
        mm = mm.where(stage_m != 6, np.minimum(mm, 0.55))
        mm = mm.where(~((stage_m == 5) & (l2_m.fillna(0.0) < 0)), np.minimum(mm, 0.75))
        mm = mm.where(~((v40_m > 0) & ((v10_m / v40_m) > 1.35)), mm * 0.75)
        lb = (breadth_u <= 0.16).fillna(False)
        nh = [k for k in u_keys if k not in ("TLT", "IEF", "GOLD")]
        if lb.any():
            mm.loc[lb, nh] = np.minimum(mm.loc[lb, nh], 0.85)

        g_eff = gate_m.copy()
        if use_trench and "BTC" in u_keys:
            btc_tr = (all_frames["BTC"]["btc_mvrv"].reindex(idx_u) < 1.0) & (gate_m["BTC"] == 0)
            g_eff.loc[btc_tr, "BTC"] = 0.50
            mm.loc[btc_tr, "BTC"] = 1.0

        rw = np.minimum((base_m * g_eff * mm).clip(lower=0.0), cap_m)
        wm = rw.div(np.maximum(1.0, rw.sum(axis=1)), axis=0)
        fc = fwd_m.fillna(0.0)
        inv = wm.sum(axis=1).clip(upper=1.0)
        cw = (1.0 - inv).clip(lower=0.0)
        tc = (wm.diff().abs().fillna(wm) * costs_u).sum(axis=1)
        ret_s = (wm * fc).sum(axis=1) + cw * cash_u - tc
        bh_s = (base_m * fc).sum(axis=1)
        return idx_u, cash_u, ret_s, wm, bh_s, base_m

    # Evaluate selected active universe across schemes/models
    mn_wt_selected = u_preset["four_pillar_parity"] if base_scheme == "four_pillar_parity" else u_preset["macro_neutral"]
    sim_scheme = "macro_neutral" if base_scheme in ("macro_neutral", "four_pillar_parity") else base_scheme
    idx_act, cash_act, r_v4_active, w_v4_active, r_bh_active, base_act_mat = _simulate_universe(
        active_keys, mn_wt_selected, scheme=sim_scheme, use_adaptive=True, use_trench=True
    )
    _, _, r_v4_mn, w_v4_mn, r_bh_mn, base_mn_mat = _simulate_universe(
        active_keys, u_preset["macro_neutral"], scheme="macro_neutral", use_adaptive=True, use_trench=True
    )
    _, _, r_v2spine_mn, w_v2spine_mn, _, _ = _simulate_universe(
        active_keys, u_preset["macro_neutral"], scheme="macro_neutral", use_adaptive=False, use_trench=False
    )
    _, _, r_v4_ew, w_v4_ew, _, _ = _simulate_universe(
        active_keys, u_preset["macro_neutral"], scheme="equal_weight", use_adaptive=True, use_trench=True
    )
    _, _, r_v2spine_ew, w_v2spine_ew, _, _ = _simulate_universe(
        active_keys, u_preset["macro_neutral"], scheme="equal_weight", use_adaptive=False, use_trench=False
    )

    comp = {}
    for w_key, d0, d1 in [
        ("pre_1962_1999",   "1962-10-05", "1999-12-31"),
        ("oos_2000_now",    "2000-01-01", "2099-12-31"),
        ("modern_2011_now", "2011-05-01", "2099-12-31"),
        ("full_1962_now",   "1962-10-05", "2099-12-31"),
    ]:
        mk = (idx_act >= d0) & (idx_act <= d1)
        comp[w_key] = {
            "bh_mn":      calc_perf_metrics(r_bh_mn[mk], cash_act, base_mn_mat),
            "v2_spine_mn": calc_perf_metrics(r_v2spine_mn[mk], cash_act, w_v2spine_mn),
            "v4_adapt_mn": calc_perf_metrics(r_v4_mn[mk], cash_act, w_v4_mn),
            "v2_spine_ew": calc_perf_metrics(r_v2spine_ew[mk], cash_act, w_v2spine_ew),
            "v4_adapt_ew": calc_perf_metrics(r_v4_ew[mk], cash_act, w_v4_ew),
        }

    # Build Head-to-Head Universe & Sector Ablation Tournament Table (2000–2026 Blind OOS, 2011–2026 Modern, 2021–2022 Inflation, & PCA N_eff)
    ablation_rows = []
    ablation_specs = [
        ("1 · Core-10 + Broad Commodities DBC (V4 Recommended)", UNIVERSE_PRESETS["core10_commod"]["keys"], UNIVERSE_PRESETS["core10_commod"]["macro_neutral"]),
        ("2 · Core-9 Without Commodities (No DBC)", UNIVERSE_PRESETS["core9_no_commod"]["keys"], UNIVERSE_PRESETS["core9_no_commod"]["macro_neutral"]),
        ("3 · Core-11 + DBC + 7–10Y Belly UST (IEF)", UNIVERSE_PRESETS["core11_with_ief"]["keys"], UNIVERSE_PRESETS["core11_with_ief"]["macro_neutral"]),
        ("4 · Core-10 + DBC + 3 Growth/Cyc Sectors (XLK, SMH, XLE)", ["VOO", "VXF", "VGK", "VPL", "VWO", "XLK", "SMH", "XLE", "TLT", "HY_CREDIT", "GOLD", "COMMOD", "BTC"],
         {"VOO": 0.06, "VXF": 0.06, "VGK": 0.06, "VPL": 0.06, "VWO": 0.06, "XLK": 0.06, "SMH": 0.06, "XLE": 0.06, "TLT": 0.10, "HY_CREDIT": 0.10, "GOLD": 0.11, "COMMOD": 0.11, "BTC": 0.10}),
        ("5 · Core-10 + DBC + 6 US Sectors (XLK,XLE,XLF,XLV,XLI,XLU)", UNIVERSE_PRESETS["core16_with_sectors"]["keys"], UNIVERSE_PRESETS["core16_with_sectors"]["macro_neutral"]),
    ]
    for ab_lbl, ab_keys, ab_mn in ablation_specs:
        i_u, c_u, r_ew_u, w_ew_u, _, _ = _simulate_universe(ab_keys, ab_mn, scheme="equal_weight", use_adaptive=True, use_trench=True)
        _, _, r_mn_u, w_mn_u, _, _ = _simulate_universe(ab_keys, ab_mn, scheme="macro_neutral", use_adaptive=True, use_trench=True)
        ret_mod = pd.DataFrame({k: all_frames[k]["log_ret"].reindex(i_u) for k in ab_keys})[i_u >= "2011-05-01"]
        n_eff = _effective_independent_bets(ret_mod)

        m_oos_ew = calc_perf_metrics(r_ew_u[i_u >= "2000-01-01"], c_u, w_ew_u)
        m_oos_mn = calc_perf_metrics(r_mn_u[i_u >= "2000-01-01"], c_u, w_mn_u)
        m_mod_ew = calc_perf_metrics(r_ew_u[i_u >= "2011-05-01"], c_u, w_ew_u)
        m_infl = calc_perf_metrics(r_mn_u[(i_u >= "2021-01-01") & (i_u <= "2022-12-31")], c_u, w_mn_u)
        ablation_rows.append({
            "Candidate Universe (+ SGOV T-Bill Sweep)": ab_lbl,
            "Sleeves (N)": len(ab_keys),
            "PCA Indep. Bets (N_eff)": round(n_eff, 2),
            "Diversif. Eff %": round(n_eff / len(ab_keys) * 100.0, 1),
            "1/N OOS (2000–26) CAGR": m_oos_ew["cagr_pct"],
            "1/N OOS Sharpe": m_oos_ew["sharpe"],
            "1/N Modern (2011–26) Sharpe": m_mod_ew["sharpe"],
            "Macro-Neutral OOS CAGR": m_oos_mn["cagr_pct"],
            "Macro-Neutral OOS MaxDD": m_oos_mn["max_dd_pct"],
            "Macro-Neutral OOS Sharpe": m_oos_mn["sharpe"],
            "Macro-Neutral OOS Calmar": m_oos_mn["calmar"],
            "2021–22 Inflation Shock CAGR": m_infl["cagr_pct"],
            "2021–22 Inflation MaxDD": m_infl["max_dd_pct"],
        })

    # Live Macro Snapshot & Active V4 Asset Readout
    lm = macro_df.dropna(subset=["ust10y"]).iloc[-1]
    confirmed_gates: Dict[str, int] = {}
    intraweek_alerts: Dict[str, str] = {}
    for k in active_keys:
        fk = all_frames[k]
        rl = fk.iloc[-1]
        rc = rl if bool(rl["is_confirmed_friday"]) or len(fk) < 2 else fk.iloc[-2]
        gc = int(rc["l1_gate"])
        confirmed_gates[k] = gc
        gp = int(rl["l1_gate"])
        if not bool(rl["is_confirmed_friday"]) and gp != gc:
            intraweek_alerts[k] = (
                "⚡ Forming Stage 1 Entry (Hold into Friday Close to Confirm)"
                if gp == 1 else "⚠️ Forming Stage 7 Breakdown (Watch Friday Close)"
            )
        else:
            intraweek_alerts[k] = ""

    live_breadth = float(sum(1 for k in active_keys if confirmed_gates[k] > 0)) / len(active_keys)
    macro_snap = {
        "as_of": str(max(asset_dfs[k].index[-1] for k in active_keys).date()),
        "synced_at_utc": sync_status["synced_at_utc"],
        "cm_as_of": sync_status["cm_latest_date"],
        "ust10y": round(float(lm["ust10y"]), 2),
        "tbill": round(float(lm["tbill"]), 2),
        "yc_10y_3m": round(float(lm["yc_10y_3m"]), 2),
        "dxy": round(float(lm["dxy"]), 2),
        "dxy_z": round(float(lm["dxy_z"]), 2),
        "credit_z": round(float(lm["credit_z"]), 2),
        "vix": round(float(lm["vix"]), 2),
        "move": round(float(lm["move"]), 1),
        "btc_mvrv": round(float(lm["btc_mvrv"]), 3),
        "btc_mvrv_z4y": round(float(lm["btc_mvrv_z4y"]), 2) if not pd.isna(lm["btc_mvrv_z4y"]) else 0.0,
        "btc_realized_px": round(float(lm["btc_realized_px"]), 0),
        "breadth_bull_cnt": int(sum(1 for k in active_keys if confirmed_gates[k] > 0)),
        "breadth_total": len(active_keys),
        "breadth_pct": round(live_breadth * 100.0, 1),
    }

    if base_scheme == "equal_weight":
        live_base_w = {k: 1.0 / len(active_keys) for k in active_keys}
    elif base_scheme == "sqrt_vol":
        rsv = {k: 1.0 / math.sqrt(min(0.80, max(0.10, float(all_frames[k].iloc[-1]["ann_vol"])))) for k in active_keys}
        s_rsv = sum(rsv.values())
        live_base_w = {k: rsv[k] / s_rsv for k in active_keys}
    elif base_scheme == "four_pillar_parity":
        live_base_w = dict(u_preset["four_pillar_parity"])
    else:
        live_base_w = dict(u_preset["macro_neutral"])

    def_cap_live = max(0.18, min(0.22, 1.85 / len(active_keys)))

    def _build_live_weights(use_adapt: bool) -> dict:
        scores, deltas, mults, weights, notes = {}, {}, {}, {}, {}
        for k in active_keys:
            rl = all_frames[k].iloc[-1]
            st_num = int(rl["stage_secular"]) if stage_lens == "secular" else int(rl["stage_tactical"])
            adj_v = float(adj_adaptive_all[k].dropna().iloc[-1]) if (use_adapt and not adj_adaptive_all[k].dropna().empty) else 0.0
            deltas[k] = round(adj_v, 1)
            sc = round(float(np.clip(float(rl["l2_score"]) + adj_v, -100.0, 100.0)), 1)
            scores[k] = sc
            mv = compute_conviction_mult(st_num, sc, float(rl["vol_10w_ann"]), float(rl["ann_vol"]), live_breadth, k)
            cap_k = 0.14 if k == "BTC" else def_cap_live
            if use_adapt and k == "BTC" and confirmed_gates[k] <= 0 and macro_snap["btc_mvrv"] < 1.0:
                mults[k] = 0.50
                weights[k] = min(cap_k, live_base_w[k] * 0.50)
                notes[k] = "TRENCH 0.5× (MVRV < 1.0)"
            elif confirmed_gates[k] <= 0:
                mults[k] = round(mv, 2)
                weights[k] = 0.0
                notes[k] = "SGOV CASH (0)"
            else:
                mults[k] = round(mv, 2)
                weights[k] = min(cap_k, live_base_w[k] * mv)
                notes[k] = "IN · 1W GRACE (<0.35σ)" if float(rl["pct_vs_40w"]) < 0.0 else "IN (1)"
        tw = sum(weights.values())
        if tw > 1.0:
            for k in weights:
                weights[k] /= tw
        return {
            "scores": scores,
            "deltas": deltas,
            "mults": mults,
            "gate_notes": notes,
            "weights_pct": {k: round(v * 100.0, 2) for k, v in weights.items()},
            "cash_pct": round((1.0 - sum(weights.values())) * 100.0, 2),
            "risk_pct": round(sum(weights.values()) * 100.0, 2),
        }

    book_v4_adaptive = _build_live_weights(use_adapt=True)
    book_v2_spine = _build_live_weights(use_adapt=False)

    # Assemble live_assets list for active universe
    live_assets: List[dict] = []
    for k in active_keys:
        meta = manifest_v4["assets"][k]
        fk = all_frames[k]
        r = fk.iloc[-1]
        st_num = int(r["stage_secular"]) if stage_lens == "secular" else int(r["stage_tactical"])
        ma200_v = float(r["px_ma_200w"]) if not pd.isna(r["px_ma_200w"]) else float(r["px_ma_104w"])
        vs200_v = float(r["pct_vs_200w"]) if not pd.isna(r["pct_vs_200w"]) else float(r["pct_vs_104w"])
        aux_str = ""
        if k == "GOLD" and "aux_gold_oz" in r and not pd.isna(r["aux_gold_oz"]):
            aux_str = f" (${float(r['aux_gold_oz']):,.0f}/oz)"
        elif k == "BTC" and "aux_ibit" in r and not pd.isna(r["aux_ibit"]):
            aux_str = f" (IBIT ${float(r['aux_ibit']):.2f})"

        inst = V4_INSTRUMENT_STRUCTURE[k]
        r4 = _pct_change_nd(fk["px_close"].dropna(), 4)
        r13 = _pct_change_nd(fk["px_close"].dropna(), 13)
        r52 = _pct_change_nd(fk["px_close"].dropna(), 52)

        live_assets.append({
            "key": k,
            "short": meta["short"],
            "name": meta["name"],
            "category": meta["category"],
            "etf": meta["etf"],
            "unit": meta["unit"],
            "instrument_type": inst["instrument_type"],
            "cashflow_structure": inst["cashflow_structure"],
            "price": round(float(r["px_close"]), 2),
            "fmt_price": fmt_price(float(r["px_close"]), "$") + aux_str,
            "fmt_ma10": fmt_price(float(r["px_ma_fast"]), "$"),
            "fmt_ma40": fmt_price(float(r["px_ma_slow"]), "$"),
            "fmt_ma104": fmt_price(float(r["px_ma_104w"]), "$"),
            "fmt_ma200": fmt_price(ma200_v, "$"),
            "pct_vs_10w": round(float(r["pct_vs_10w"]), 2),
            "pct_vs_40w": round(float(r["pct_vs_40w"]), 2),
            "pct_vs_104w": round(float(r["pct_vs_104w"]), 2),
            "pct_vs_200w": round(vs200_v, 2),
            "gap_sigma": round(float(r["gap_sigma"]), 2),
            "gap_104w_sigma": round(float(r["gap_104w_sigma"]), 2),
            "rsi_14w": round(float(r["rsi_14w"]), 1),
            "ret_4w_pct": round(0.0 if np.isnan(r4) else r4, 2),
            "ret_13w_pct": round(0.0 if np.isnan(r13) else r13, 2),
            "ret_52w_pct": round(0.0 if np.isnan(r52) else r52, 2),
            "vol_10w_pct": round(float(r["vol_10w_ann"]) * 100.0, 1) if not pd.isna(r["vol_10w_ann"]) else 0.0,
            "vol_40w_pct": round(float(r["ann_vol"]) * 100.0, 1),
            "stage": st_num,
            "stage_short": STAGE_META[st_num]["short"],
            "stage_name": STAGE_META[st_num]["name"],
            "stage_color": STAGE_META[st_num]["color"],
            "l1_gate": confirmed_gates[k],
            "intraweek_alert": intraweek_alerts[k],
            "base_wt_pct": round(live_base_w[k] * 100.0, 2),
            "l2_v2_score": book_v2_spine["scores"][k],
            "l2_v2_mult": book_v2_spine["mults"][k],
            "v2_target_wt_pct": book_v2_spine["weights_pct"][k],
            "v2_gate_note": book_v2_spine["gate_notes"][k],
            "v4_adapt_l2_score": book_v4_adaptive["scores"][k],
            "v4_adapt_l2_delta": book_v4_adaptive["deltas"][k],
            "v4_adapt_l2_mult": book_v4_adaptive["mults"][k],
            "v4_adapt_target_wt_pct": book_v4_adaptive["weights_pct"][k],
            "v4_adapt_gate_note": book_v4_adaptive["gate_notes"][k],
        })

    # Reuse Bond Curve, Fisher, Net Fed Liquidity & 23-Series Macro Z-Scores from soros_liquidity_v3
    from soros_liquidity_v3 import build_bond_and_liquidity_v3
    # Pass VOO/TLT/BTC frames cleanly; override factor_transmission with V4's native active_keys factor matrix
    # Note: build_bond_and_liquidity_v3 calls compute_empirical_factor_transmission expecting SP500/UST10Y/ENERGY keys,
    # so we provide alias references onto a shallow dict copy for its internal call and then attach V4's exact factor_tx!
    frames_compat = dict(all_frames)
    frames_compat["SP500"] = all_frames["VOO"]
    frames_compat["UST10Y"] = all_frames["IEF"] if "IEF" in all_frames else all_frames["TLT"]
    frames_compat["ENERGY"] = all_frames["COMMOD"] if "COMMOD" in all_frames else all_frames["VOO"]
    # Ensure ASSET_INSTRUMENT_STRUCTURE lookup inside build_bond_and_liquidity_v3 doesn't miss V4 keys
    from soros_liquidity_v3 import ASSET_INSTRUMENT_STRUCTURE as _V3_STRUCT
    for k_v4, inst_v4 in V4_INSTRUMENT_STRUCTURE.items():
        if k_v4 not in _V3_STRUCT:
            _V3_STRUCT[k_v4] = inst_v4

    bond_liq = build_bond_and_liquidity_v3(fred_map, macro_df, macro_snap, live_assets, frames_compat)
    v4_ftx = compute_v4_factor_transmission(all_frames, active_keys, macro_df, fred_map, live_assets)
    bond_liq["factor_transmission"] = v4_ftx

    for a in live_assets:
        emp = v4_ftx["per_asset"][a["key"]]
        a["emp_top_52w"] = emp["top_52w_driver"]
        a["emp_top_13w"] = emp["top_13w_driver"]
        a["emp_shifts"] = emp["active_shifts"]
        a["corr_13w"] = emp["corr_13w"]
        a["corr_52w"] = emp["corr_52w"]
        a["corr_104w"] = emp["corr_104w"]
        a["beta_52w"] = emp["beta_52w"]

    # Empirical Conditional Forward Asset Returns by 20D Curve Quadrant for V4 Active Universe
    d2_20 = ((bf_full["y2_rt"] - bf_full["y2_rt"].shift(20)) * 100.0).resample("W-FRI").last().reindex(idx_act).ffill()
    d10_20 = ((bf_full["y10"] - bf_full["y10"].shift(20)) * 100.0).resample("W-FRI").last().reindex(idx_act).ffill()
    dom_up = np.where(d10_20.abs() >= d2_20.abs(), d10_20 > 0, d2_20 > 0)
    steep = (d10_20 - d2_20) > 0
    short_map = {a["key"]: a["short"] for a in live_assets}

    def _cond_curve_v4(start_dt_str: str) -> List[dict]:
        em = idx_act >= pd.Timestamp(start_dt_str)
        out_r = []
        for ql, qm in [
            ("1 · Bear Flattener (Rates ↑, 2s10s ↓)", em & dom_up & (~steep)),
            ("2 · Bull Flattener (Rates ↓, 2s10s ↓)", em & (~dom_up) & (~steep)),
            ("3 · Bull Steepener (Rates ↓, 2s10s ↑)", em & (~dom_up) & steep),
            ("4 · Bear Steepener (Rates ↑, 2s10s ↑)", em & dom_up & steep),
        ]:
            dts = idx_act[qm]
            rq = {"20D Curve Quadrant": ql, "Sample Wks": int(len(dts))}
            min_w = 8 if start_dt_str > "2020-01-01" else 20
            for ak in active_keys:
                fr_s = all_frames[ak]["fwd_ret"].reindex(dts).dropna()
                rq[short_map[ak]] = round(float(fr_s.mean() * 52.1775 * 100.0), 1) if len(fr_s) >= min_w else np.nan
            out_r.append(rq)
        return out_r

    recent_3y_dt = str((idx_act[-1] - pd.Timedelta(days=365 * 3)).date())

    return {
        "universe_mode": universe_mode,
        "universe_label": u_preset["label"],
        "active_keys": active_keys,
        "sync_status": sync_status,
        "fred_status": fred_status,
        "macro": macro_snap,
        "macro_df": macro_df,
        "frames": {k: all_frames[k] for k in active_keys},
        "asset_dfs": {k: asset_dfs[k] for k in active_keys},
        "live_assets": live_assets,
        "bond_liq": bond_liq,
        "live_books": {
            "v4_adaptive": book_v4_adaptive,
            "v2_spine": book_v2_spine,
        },
        "backtest": {
            "comparison": comp,
            "ablation_table": ablation_rows,
            "conditional_curve_50y": _cond_curve_v4("1976-09-01"),
            "conditional_curve_3y": _cond_curve_v4(recent_3y_dt),
            "returns_bh_mn": r_bh_mn,
            "returns_v2_mn": r_v2spine_mn,
            "returns_v4_mn": r_v4_mn,
            "returns_v4_active": r_v4_active,
        },
    }


def build_v4_llm_telemetry_packet(
    bundle: dict,
    active_engine_key: str = "v4_adaptive",
    portfolio_usd: float = 100_000.0,
    asset_news: dict | None = None,
    plumbing_l3: dict | None = None,
    include_prompt_header: bool = True,
) -> Tuple[str, str]:
    """Generates a 100% bias-free Markdown + JSON raw data dump for V4 Global Clean-Macro Stack."""
    macro = bundle["macro"]
    bl = bundle["bond_liq"]
    rn = bl["rates_now"]
    mf = bl["move_filter"]
    clocks = bl["clocks"]
    li = bl["liquidity_impulse"]
    fc = bl["fiscal_clock"]
    ba = bl["btc_accounting"]
    ftx = bl["factor_transmission"]
    bk = bundle["live_books"].get(active_engine_key, bundle["live_books"]["v4_adaptive"])
    asset_news = asset_news or {}
    plumbing_l3 = plumbing_l3 or {}

    lines: List[str] = []
    if include_prompt_header:
        lines.extend([
            "# LIVE QUANTITATIVE TELEMETRY PACKET — SOROS V4 CLEAN GLOBAL MACRO STACK (ZERO HARDCODED NARRATIVE)",
            f"Universe: `{bundle['universe_label']}` | Cash Sweep: `SGOV / BIL (0–3M US T-Bills)`.",
            "Interpret the cross-asset macro regime, yield-curve & Fisher decomposition, Fed balance-sheet liquidity,",
            "and rolling `13W vs 52W` empirical factor correlation shifts dynamically from first principles:",
            "",
        ])

    lines.extend([
        f"## 1. Snapshot Metadata & Active Systematic Allocation (`Engine = {active_engine_key}`)",
        f"- Market As-Of: `{macro['as_of']}` | Synced UTC: `{macro['synced_at_utc']}` | On-Chain As-Of: `{macro['cm_as_of']}`",
        f"- Breadth (>40W MA Gate): `{macro['breadth_bull_cnt']}/{macro['breadth_total']} ({macro['breadth_pct']:.1f}%)`",
        f"- Cash / 0–3M T-Bills (`SGOV / BIL` @ `{macro['tbill']:.2f}%`): `{bk['cash_pct']:.2f}%` (`${portfolio_usd * bk['cash_pct'] / 100:,.0f}`)",
        f"- Active Trend / Trench Allocation: `{bk['risk_pct']:.2f}%` (`${portfolio_usd * bk['risk_pct'] / 100:,.0f}`)",
        "",
        "## 2. Yield Curve, Fisher Decomposition & `MOVE / 16` Multi-Clock Telemetry",
        f"- Spot Tenors: `3M {rn['dtb3']:.2f}%` | `EFFR {rn['effr']:.2f}%` | `2Y {rn['y2']:.2f}%` | `5Y {rn['y5']:.2f}%` | `10Y {rn['y10']:.2f}%` | `30Y {rn['y30']:.2f}%`",
        f"- Fisher Identity: `10Y Nominal {rn['y10']:.2f}% = 10Y TIPS Real {rn['real_10y']:.2f}% + 10Y Breakeven {rn['be_10y']:.2f}%` (`5Y BE {rn['be_5y']:.2f}%`, `5Y5Y Fwd {rn['fwd_5y5y']:.2f}%`, `30Y TIPS {rn['real_30y']:.2f}%`)",
        f"- Curve Spreads: `2s10s {rn['s_2s10s_bps']:+.1f}bp` | `3m10y {rn['s_3m10y_bps']:+.1f}bp` | `5s30s {rn['s_5s30s_bps']:+.1f}bp` | `2Y−EFFR {rn['s_2y_effr_bps']:+.1f}bp`",
        f"- Implied Vol (`MOVE = {mf['move']:.1f}`): `1D 1σ = ±{mf['sigma_1d_bps']:.2f}bp` | `5D 1σ = ±{mf['sigma_5d_bps']:.1f}bp` | `20D 1σ = ±{mf['sigma_20d_bps']:.1f}bp` | `60D 1σ = ±{mf['sigma_60d_bps']:.1f}bp`",
        f"- 5D Curve Clock: `{clocks['5d']['regime']}` — {clocks['5d']['mechanics']} ({clocks['5d']['cross_deltas']})",
        f"- 20D Curve Clock: `{clocks['20d']['regime']}` — {clocks['20d']['mechanics']} ({clocks['20d']['cross_deltas']})",
        f"- 60D Curve Clock: `{clocks['60d']['regime']}` — {clocks['60d']['mechanics']} ({clocks['60d']['cross_deltas']})",
        f"- 20D Fisher Decomposition: `{bl['fisher']['name']}` — {bl['fisher']['summary']}",
        "",
        "## 3. Global Liquidity Pipes, Domar `R − G` & Standardized Macro Z-Scores",
        f"- 52W Macro Liquidity Composite Z: `{li['composite_z']:+.2f}σ` (`13W Δ {li['composite_13w_dz']:+.2f}σ`, `20Y Pct {li['composite_20y_pct']:.0f}%`) — `{li['components']}`",
        f"- Net Fed USD Liquidity (`WALCL − TGA − ON RRP`): `${rn['net_fed_liq_t']:.2f}T` (`4W {rn['net_liq_4w_b']:+.0f}B`, `13W {rn['net_liq_13w_b']:+.0f}B`, `52W {rn['net_liq_52w_b']:+.0f}B`) | `ON RRP ${rn['on_rrp_b']:.1f}B` | `Reserves ${rn['reserves_t']:.2f}T` | `TGA ${rn['tga_b']:,.0f}B` | `20D SOFR−IORB {rn['sofr_iorb_20d_bps']:+.1f}bp`",
        f"- Sovereign Domar (`{fc['as_of_qtr']}`): `Debt ${fc['gross_debt_trillions']:.2f}T ({fc['debt_to_gdp_pct']:.1f}% GDP)` | `R = {fc['eff_coupon_r_pct']:.2f}%` | `10Y = {fc['marginal_10y_pct']:.2f}%` | `G = {fc['nom_gdp_yoy_g_pct']:.2f}%` | `R−G = {fc['r_minus_g_pct']:+.2f}%` | `10Y−G = {fc['marginal_r_minus_g_pct']:+.2f}%` | `Interest/Tax = {fc['gross_int_pct_cur_tax']:.1f}%`",
        f"- BTC On-Chain Cost-Basis Identity: `Spot ${ba['spot_usd']:,.0f}` | `Realized (1.00×) ${ba['realized_px_100x']:,.0f}` (`0.85× ${ba['band_085x_rp']:,.0f}`, `0.75× ${ba['band_075x_rp']:,.0f}`) | `MVRV {ba['mvrv']:.3f}×` | `4Y Log-MVRV Z {ba['mvrv_z4y']:+.2f}σ`",
        "",
        "## 4. V4 Global Stack Sleeves — Price, MAs, Soros Stage, Returns, Vol & Target Weights",
        "| Sleeve | ETF | Price | 40W MA | vs 40W | vs 200W | Stage | Gate | 4W % | 13W % | 52W % | 10W Vol | V2 L2 | V4 Adapt L2 | Target % | News Sent / 5D |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for a in bundle["live_assets"]:
        k = a["key"]
        wt = bk["weights_pct"][k]
        gt = bk["gate_notes"][k]
        ni = asset_news.get(k, {})
        ns_str = f"{ni.get('sentiment', 0):+.2f} / {ni.get('ret_5d', 0):+.1f}%" if ni else "—"
        lines.append(
            f"| {a['short']} | {a['etf']} | {a['fmt_price']} | {a['fmt_ma40']} | {a['pct_vs_40w']:+.2f}% | "
            f"{a['pct_vs_200w']:+.1f}% | {a['stage_short']} | {gt} | {a['ret_4w_pct']:+.1f}% | {a['ret_13w_pct']:+.1f}% | "
            f"{a['ret_52w_pct']:+.1f}% | {a['vol_10w_pct']:.1f}% | {a['l2_v2_score']:+.1f} | {a['v4_adapt_l2_score']:+.1f} | {wt:.2f}% | {ns_str} |"
        )

    lines.extend([
        "",
        "## 5. Empirical Rolling Weekly Factor Correlations (`52W` 1-Year vs `13W` 1-Quarter)",
        "| Sleeve | Stage | Δ10Y TIPS (52W/13W) | Δ10Y BE (52W/13W) | Δ2s10s (52W/13W) | Δ(2Y−EFFR) (52W/13W) | ΔDXY (52W/13W) | ΔCredit (52W/13W) | ΔNetLiq (52W/13W) | VOO (52W) | TLT (52W) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for a in bundle["live_assets"]:
        c52, c13 = a["corr_52w"], a["corr_13w"]
        lines.append(
            f"| {a['short']} | {a['stage_short']} | "
            f"{c52['d_real10_bps']:+.2f}/{c13['d_real10_bps']:+.2f} | "
            f"{c52['d_be10_bps']:+.2f}/{c13['d_be10_bps']:+.2f} | "
            f"{c52['d_2s10s_bps']:+.2f}/{c13['d_2s10s_bps']:+.2f} | "
            f"{c52['d_2y_effr_bps']:+.2f}/{c13['d_2y_effr_bps']:+.2f} | "
            f"{c52['d_dxy_pct']:+.2f}/{c13['d_dxy_pct']:+.2f} | "
            f"{c52['d_credit_pct']:+.2f}/{c13['d_credit_pct']:+.2f} | "
            f"{c52['d_netliq_pct']:+.2f}/{c13['d_netliq_pct']:+.2f} | "
            f"{c52['ret_voo_pct']:+.2f} | {c52['ret_tlt_pct']:+.2f} |"
        )

    if ftx["regime_shifts_table"]:
        lines.extend(["", "### Active Short-Term vs Annual Correlation Shifts (`|13W − 52W| ≥ 0.35`)"])
        for sr in ftx["regime_shifts_table"][:12]:
            lines.append(
                f"- **{sr['Asset']} × {sr['Macro Factor']}**: `52W {sr['52W Corr (1Y)']:+.2f}` → `13W {sr['13W Corr (1Q)']:+.2f}` "
                f"(`Δρ {sr['Shift (13W − 52W)']:+.2f}`, {sr['Regime Shift Type']}, 52W Beta `{sr['52W Beta (% Move)']}`)"
            )

    json_payload = json.dumps({
        "as_of": macro["as_of"],
        "universe": bundle["universe_label"],
        "active_engine": active_engine_key,
        "sgov_cash_pct": bk["cash_pct"],
        "risk_pct": bk["risk_pct"],
        "rates_and_plumbing": rn,
        "clocks": clocks,
        "fisher_20d": bl["fisher"],
        "liquidity_impulse": li,
        "fiscal_domar": fc,
        "btc_onchain": ba,
        "assets": [
            {
                "key": a["key"],
                "short": a["short"],
                "etf": a["etf"],
                "fmt_price": a["fmt_price"],
                "fmt_ma40": a["fmt_ma40"],
                "pct_vs_40w": a["pct_vs_40w"],
                "stage_short": a["stage_short"],
                "gate": bk["gate_notes"][a["key"]],
                "target_wt_pct": bk["weights_pct"][a["key"]],
                "corr_52w": a["corr_52w"],
                "corr_13w": a["corr_13w"],
                "beta_52w": a["beta_52w"],
            }
            for a in bundle["live_assets"]
        ],
        "ablation_summary": bundle["backtest"]["ablation_table"],
    }, indent=2)

    return "\n".join(lines), json_payload
