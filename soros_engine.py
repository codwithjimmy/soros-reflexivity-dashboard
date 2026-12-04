"""
First-Principles & Anti-Hindsight Sorosian Two-Layer Reflexivity Engine (`soros_engine.py`).

Red-Teamed Design Guarantees:
1. Zero Lookahead Bias:
   - Friday EOD signals (`W-FRI`) execute at next week's Monday price (`exec_tr.shift(-1)` -> `exec_tr.shift(-2)`), plus round-trip friction (15 bps ETFs / 30 bps Crypto & Commodities), with gated/trimmed cash earning historical 3M US T-Bills.
   - Live mid-week ticks separate the Official Confirmed Friday Signal from Intra-Week Live Trigger Alerts (eliminating intra-week whipsaw).
2. Zero Fixed-Level Regime Hindsight:
   - All Layer 2 macro feeds (`10Y Yield`, `DXY`, `HYG/IEF Credit Spread`, `VIX`, `MOVE`) use strictly causal rolling 52W z-scores.
   - Bitcoin On-Chain `MVRV` uses a causal rolling 4-year (`208W`) log-MVRV z-score (adapting automatically to diminishing cycle peaks) combined with the hard economic cost-basis anchor (`MVRV < 1.0` = spot below Network Realized Price).
3. First-Principles Asset-Class Reflexive Polarity (`x = phi(y)`):
   - Growth/Equities/Credit/BTC vs. Cyclical Inflationary Commodities (`Energy`, `Copper`) vs. Monetary Gold (`Real Rates + Debasement`) vs. Safe-Haven Duration (`TLT`, `IEF`) vs. Carry-Unwind FX (`JPY / FXY`).
4. Orthogonal Pillar 3 + True Two-Way Reflexive Feedback Coupling (`y <-> x`):
   - Measures 2-Year (`104W`) secular equilibrium stretch (avoiding double-counting Layer 1's `40W` MA), post-Stage-8 washout depth, and 13-week Financial Conditions Impulse divergence (`Δ13W FCI` choking off stretched booms vs. amplifying early Stage 1–3 recoveries).
5. Zero-Winner-Hindsight Macro-Neutral Base Sleeves (alongside `1/N` Equal-Weight, `1/√Vol` Risk-Tempered, and Growth-Tilted options).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from live_data_loader import LIVE_ASSET_TICKERS, load_seed_and_sync_live

STAGE_META = {
    1: {"short": "1 · Unrecog.", "name": "Stage 1 · Unrecognized Trend", "color": "#2dd4bf", "x": 11, "y": 73},
    2: {"short": "2 · Accel.",   "name": "Stage 2 · Acceleration",       "color": "#34d399", "x": 23, "y": 57},
    3: {"short": "3 · Sec. Test","name": "Stage 3 · Secondary Test",     "color": "#60a5fa", "x": 35, "y": 62},
    4: {"short": "4 · Convict.", "name": "Stage 4 · Rising Conviction",  "color": "#818cf8", "x": 48, "y": 35},
    5: {"short": "5 · Climax",   "name": "Stage 5 · Far-From-Equilibrium Climax", "color": "#f59e0b", "x": 61, "y": 14},
    6: {"short": "6 · Twilight", "name": "Stage 6 · Twilight Period",    "color": "#fb923c", "x": 73, "y": 27},
    7: {"short": "7 · Cross.",   "name": "Stage 7 · Crossover",          "color": "#f87171", "x": 85, "y": 54},
    8: {"short": "8 · Bust",     "name": "Stage 8 · Liquidity De-Grossing (Bust)", "color": "#ef4444", "x": 95, "y": 82},
}

# Zero-Winner-Bias Macro-Neutral Base Sleeves (Sum = 100.0%):
# - 6 Global Equity Indices (40.0% total -> exact 6.67% each: zero US/Tech/AI hindsight bias!)
# - 3 Real Commodities (24.0% total -> exact 8.00% each: Gold, Energy, Copper equal!)
# - 4 Rates, Credit & Carry-Unwind FX (28.0% total -> exact 7.00% each: TLT, IEF, HYG, FXY equal!)
# - 1 Digital Reflexive Reserve (8.0% -> BTC)
MACRO_NEUTRAL_WEIGHTS: Dict[str, float] = {
    "SP500":     1.0 / 15.0,  # 6.67%
    "NASDAQ":    1.0 / 15.0,  # 6.67%
    "SEMIS":     1.0 / 15.0,  # 6.67%
    "RUT":       1.0 / 15.0,  # 6.67%
    "NIKKEI":    1.0 / 15.0,  # 6.67%
    "CHINA_HSI": 1.0 / 15.0,  # 6.67%
    "GOLD":      0.08,        # 8.00%
    "ENERGY":    0.08,        # 8.00%
    "COPPER":    0.08,        # 8.00%
    "TLT":       0.07,        # 7.00%
    "UST10Y":    0.07,        # 7.00%
    "HY_CREDIT": 0.07,        # 7.00%
    "JPY_USD":   0.07,        # 7.00%
    "BTC":       0.08,        # 8.00%
}

STRATEGIC_GROWTH_WEIGHTS: Dict[str, float] = {
    "SP500": 0.10, "NASDAQ": 0.10, "SEMIS": 0.08, "RUT": 0.05, "NIKKEI": 0.05, "CHINA_HSI": 0.05,
    "BTC": 0.08, "GOLD": 0.09, "ENERGY": 0.07, "COPPER": 0.06,
    "TLT": 0.08, "UST10Y": 0.07, "HY_CREDIT": 0.07, "JPY_USD": 0.05,
}

SINGLE_CAPS = {"BTC": 0.14, "SEMIS": 0.15, "DEFAULT": 0.18}


def fmt_price(px: float, unit: str) -> str:
    if pd.isna(px):
        return "N/A"
    dec = 0 if abs(px) >= 1000 else (2 if abs(px) >= 10 else 3)
    s = f"{px:,.{dec}f}"
    if unit in ("$", "¥"):
        return f"{unit}{s}"
    if unit in ("$/oz", "$/lb"):
        return f"${s}"
    return f"{s} {unit}"


def causal_zscore(s: pd.Series, win: int = 52, min_p: int = 20) -> pd.Series:
    mu = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std().replace(0, np.nan)
    return ((s - mu) / sd).clip(-3.0, 3.0).fillna(0.0)


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0.0).rolling(period, min_periods=period).mean()
    down = (-delta.clip(upper=0.0)).rolling(period, min_periods=period).mean()
    rs = up / down.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def build_causal_macro_weekly(asset_dfs: Dict[str, pd.DataFrame], macro_raw: dict, cm_df: pd.DataFrame) -> pd.DataFrame:
    last_dt = max(df.index[-1] for df in asset_dfs.values())
    # Ensure W-FRI index covers through the Friday on or after last_dt
    end_fri = last_dt + pd.Timedelta(days=(4 - last_dt.weekday()) % 7)
    idx = pd.date_range("1960-01-01", end_fri, freq="W-FRI")
    m = pd.DataFrame(index=idx)

    m["tbill"] = macro_raw["tbill"].resample("W-FRI").last().reindex(idx).ffill()
    m["ust10y"] = macro_raw["ust10y"].resample("W-FRI").last().reindex(idx).ffill()
    m["yc_10y_3m"] = m["ust10y"] - m["tbill"]
    m["ust10y_ma26"] = m["ust10y"].rolling(26, min_periods=10).mean()
    m["rate_z"] = -causal_zscore(m["ust10y"], 52)  # + when yields falling vs 1Y history

    m["dxy"] = macro_raw["dxy"].resample("W-FRI").last().reindex(idx).ffill()
    m["dxy_ma26"] = m["dxy"].rolling(26, min_periods=10).mean()
    m["dxy_z"] = -causal_zscore(np.log(m["dxy"].clip(lower=1.0)), 52)  # + when USD weakening

    hy_wk = asset_dfs["HY_CREDIT"]["TotalReturn"].resample("W-FRI").last().reindex(idx).ffill()
    ust_wk = asset_dfs["UST10Y"]["TotalReturn"].resample("W-FRI").last().reindex(idx).ffill()
    m["credit_ratio"] = hy_wk / ust_wk
    m["credit_ratio_ma26"] = m["credit_ratio"].rolling(26, min_periods=10).mean()
    m["credit_z"] = causal_zscore(np.log(m["credit_ratio"].clip(lower=1e-6)), 52)  # + when spreads tightening

    sp_wk = asset_dfs["SP500"]["TotalReturn"].resample("W-FRI").last().reindex(idx).ffill()
    sp_rvol = np.log(sp_wk / sp_wk.shift(1)).rolling(13, min_periods=6).std() * math.sqrt(52) * 100.0
    m["vix"] = macro_raw["vix"].resample("W-FRI").last().reindex(idx).ffill()
    m["eff_vix"] = m["vix"].combine_first(sp_rvol)
    m["vix_ma26"] = m["eff_vix"].rolling(26, min_periods=10).mean()
    m["vix_z"] = causal_zscore(np.log(m["eff_vix"].clip(lower=5.0)), 52)  # + when VIX spiking

    m["move"] = macro_raw["move"].resample("W-FRI").last().reindex(idx).ffill()
    m["move_ma26"] = m["move"].rolling(26, min_periods=10).mean()
    m["move_z"] = causal_zscore(np.log(m["move"].clip(lower=20.0)), 52)

    # First-Principles Asset-Class Manipulative Functions x = phi(y) in [-1, +1]:
    m["fci_risk"] = np.tanh((0.45 * m["credit_z"] + 0.30 * m["rate_z"] + 0.25 * m["dxy_z"]) / 1.25)
    m["fci_commodity"] = np.tanh((0.50 * m["credit_z"] + 0.50 * m["dxy_z"]) / 1.25)
    m["fci_gold"] = np.tanh((0.45 * m["rate_z"] + 0.45 * m["dxy_z"] + 0.10 * m["move_z"]) / 1.25)
    m["fci_duration"] = np.tanh((0.60 * m["rate_z"] - 0.25 * m["credit_z"] - 0.15 * m["move_z"]) / 1.25)
    m["fci_jpy"] = np.tanh((0.45 * m["rate_z"] + 0.30 * m["vix_z"] + 0.25 * m["dxy_z"]) / 1.25)
    m["fci_delta13"] = (m["fci_risk"] - m["fci_risk"].shift(13)).fillna(0.0)

    # Bitcoin On-Chain MVRV + T+0 spot anchoring to latest CoinMetrics Network Realized Price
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


def build_asset_weekly_frame(key: str, df_daily: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
    wk = pd.DataFrame()
    wk["tr_close"] = df_daily["TotalReturn"].resample("W-FRI").last()
    wk["px_close"] = df_daily["Price"].resample("W-FRI").last()
    wk["exec_tr"] = df_daily["TotalReturn"].resample("W-FRI").first()
    if "AuxUSDJPY" in df_daily.columns:
        wk["aux_usdjpy"] = df_daily["AuxUSDJPY"].resample("W-FRI").last()
    wk = wk.dropna(subset=["tr_close", "exec_tr"])

    # Track whether the very last weekly row is a completed Friday or a live intra-week (Mon-Thu) preview
    last_daily_dt = df_daily.index[-1]
    wk["is_confirmed_friday"] = True
    if last_daily_dt.weekday() < 4 and len(wk) > 0:
        wk.iloc[-1, wk.columns.get_loc("is_confirmed_friday")] = False

    wk["next_tr"] = wk["exec_tr"].shift(-1)
    wk["next2_tr"] = wk["exec_tr"].shift(-2)
    wk["fwd_ret"] = (wk["next2_tr"] / wk["next_tr"] - 1.0).fillna(wk["tr_close"].shift(-1) / wk["next_tr"] - 1.0)

    # Layer 1 MAs & Volatility (10W Fast, 40W Tactical, 104W 2Y Cycle, 200W 4Y Secular)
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

        # Check multi-year secular structure (104W 2Y & 200W 4Y MAs)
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
            # A true Stage 8 Bust requires breaking the 200W (4Y) secular trend too (or having no rising 200W support)
            below_both_secular = (not above_200w) and (not pd.isna(r["ma_104w"]) and p < r["ma_104w"])
            true_secular_bust = (not (above_200w and rising_200w)) and (
                g <= -0.85
                or (below_both_secular and (g <= -0.50 or r["dd_52w"] <= -0.35))
                or (v < 0 and r["min_gap_13w"] <= -1.00 and g <= -0.40)
            )
            st_tac = 8 if true_secular_bust else 7

            # Under the Hierarchical Secular Soros Lens:
            # If 2Y (104W) & 4Y (200W) secular trends are rising & holding:
            # - A shallow <3.5% dip near highs (`dd_52w > -0.10`) is Stage 6 Twilight / Rollover Test
            # - A deeper >=10% shakeout (`dd_52w <= -0.10`, e.g. Gold, Copper, Semis, Nasdaq) is a Secular Stage 3 Secondary Test!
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

    # --- FIRST-PRINCIPLES REFLEXIVE LAYER 2 ---
    ma = macro_df.reindex(wk.index).ffill()

    # Pillar 1: Asset-Class Manipulative Function (Credit / Rates / DXY Polarity)
    if key in ("UST10Y", "TLT"):
        p1 = ma["fci_duration"].fillna(0.0)
    elif key in ("ENERGY", "COPPER"):
        p1 = ma["fci_commodity"].fillna(0.0)
    elif key == "GOLD":
        p1 = ma["fci_gold"].fillna(0.0)
    elif key == "JPY_USD":
        p1 = ma["fci_jpy"].fillna(0.0)
    else:
        p1 = ma["fci_risk"].fillna(0.0)
    wk["p1_liq"] = p1

    # Pillar 2: Causal Volatility & Margin/VaR Stress
    vol_ratio = (wk["vol_10w_ann"] / wk["ann_vol"]).fillna(1.0)
    own_vol_score = np.tanh((1.05 - vol_ratio) * 2.5)
    if key in ("UST10Y", "TLT"):
        p2 = (0.50 * np.tanh(-ma["move_z"].fillna(0.0) / 1.5) + 0.50 * own_vol_score).clip(-1.0, 1.0)
    elif key in ("GOLD", "JPY_USD"):
        p2 = own_vol_score.clip(-1.0, 1.0)
    else:
        p2 = (0.55 * np.tanh(-ma["vix_z"].fillna(0.0) / 1.5) + 0.45 * own_vol_score).clip(-1.0, 1.0)
    wk["p2_vol"] = p2

    # Pillar 3: Orthogonal 2Y Secular Stretch (`104W` sigma) + Washout Asymmetry + On-Chain MVRV + Two-Way Reflexive Loop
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

    # Two-Way Reflexive Feedback Coupling (y <-> x):
    p1_delta13 = (p1 - p1.shift(13)).fillna(0.0)
    reflexive_choke = np.where((wk["gap_sigma"] > 1.10) & (p1_delta13 < -0.15), -0.45, 0.0)
    reflexive_boost = np.where((wk["gap_sigma"] >= 0.0) & (wk["gap_sigma"] <= 1.05) & (p1_delta13 > 0.15), 0.25, 0.0)

    wk["p3_val"] = (p3_raw + reflexive_choke + reflexive_boost).clip(-1.0, 1.0)
    wk["p1_delta13"] = p1_delta13
    wk["reflexive_regime"] = np.where(
        reflexive_choke < 0, "Choke Divergence",
        np.where(reflexive_boost > 0, "Self-Reinforcing", "Neutral Coupling")
    )

    wk["l2_score"] = ((0.40 * wk["p1_liq"] + 0.30 * wk["p2_vol"] + 0.30 * wk["p3_val"]) * 100.0).round(1)
    return wk


def calc_perf_metrics(r: pd.Series, rf: pd.Series, w_mat: pd.DataFrame | None = None) -> dict:
    r = r.dropna()
    if len(r) < 10:
        return {}
    rf_al = rf.reindex(r.index).fillna(0.0)
    yrs = len(r) / 52.1775
    eq = np.exp(np.log1p(r.clip(lower=-0.99)).cumsum())
    cagr = float(eq.iloc[-1] ** (1.0 / yrs) - 1.0)
    vol = float(r.std() * math.sqrt(52.1775))
    ex = r - rf_al
    sharpe = float((ex.mean() * 52.1775) / vol) if vol > 0 else 0.0
    dn = r[r < 0]
    dvol = float(dn.std() * math.sqrt(52.1775)) if len(dn) > 2 else 0.0
    sortino = float((ex.mean() * 52.1775) / dvol) if dvol > 0 else 0.0
    dd = float((eq / eq.cummax() - 1.0).min())
    calmar = float(cagr / abs(dd)) if dd < 0 else 0.0
    avg_inv = float(w_mat.reindex(r.index).sum(axis=1).mean() * 100.0) if w_mat is not None else 100.0
    return {
        "years": round(yrs, 1),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "avg_invested_pct": round(avg_inv, 1),
    }


def compute_conviction_mult(stage: int, l2_score: float, v10: float, v40: float, breadth: float, key: str) -> float:
    """Smooth continuous Soros conviction multiplier in [0.42x, 1.45x] with Twilight & Vol-Spike brakes."""
    mult = 1.0 + 0.45 * math.tanh(l2_score / 35.0)
    if stage == 6:
        mult = min(mult, 0.55)
    elif stage == 5 and l2_score < 0:
        mult = min(mult, 0.75)
    if not pd.isna(v10) and not pd.isna(v40) and v40 > 0 and (v10 / v40) > 1.35:
        mult *= 0.75
    if breadth <= 0.16 and key not in ("TLT", "UST10Y", "GOLD", "JPY_USD"):
        mult = min(mult, 0.85)
    return float(mult)


def build_dynamic_asset_narrative(key: str, row: dict, macro: dict) -> str:
    px_s = row["fmt_price"]
    ma40_s = row["fmt_ma40"]
    ma104_s = row["fmt_ma104"]
    vs40 = row["pct_vs_40w"]
    vs104 = row["pct_vs_104w"]
    l2 = row["l2_score"]
    wt = row["target_wt_pct"]
    base_w = row["base_wt_pct"]
    tb = macro["tbill"]
    st_name = row["stage_name"]

    if key == "BTC":
        mvrv = macro["btc_mvrv"]
        rp = macro["btc_realized_px"]
        if row["l1_gate"] == 0:
            val_desc = (
                f"Live CoinMetrics MVRV has compressed to {mvrv:.2f}x (spot below ${rp:,.0f} Network Realized Price)"
                if mvrv <= 1.02
                else f"Live CoinMetrics MVRV sits at {mvrv:.2f}x (vs ${rp:,.0f} Network Realized Price)"
            )
            return (
                f"In {st_name} at {px_s} ({vs40:+.1f}% vs {ma40_s} 40W anchor) as tightening macro liquidity keeps the weekly trend gate closed. "
                f"{val_desc}, flagging prime Stage 8 accumulation value while holding 0% (earning {tb:.2f}% T-Bills) until weekly price reclaims {ma40_s} + 10W SMA."
            )
    if key in ("TLT", "UST10Y") and row["l1_gate"] == 0:
        return (
            f"Trading at {px_s} ({vs40:+.1f}% vs {ma40_s} 40W anchor) in {st_name} as {macro['ust10y']:.2f}% 10Y yields pressure bond duration alongside risk assets. "
            f"Allocated 0% (parked in zero-duration {tb:.2f}% 3M T-Bills instead of its {base_w:.1f}% sleeve) until {row['short']} closes back above {ma40_s}."
        )
    if key == "JPY_USD" and row["l1_gate"] == 0:
        fx_note = f" (~{row['aux_usdjpy']:.1f} ¥/$)" if row.get("aux_usdjpy") else ""
        return (
            f"Long-Yen trust FXY at {px_s}{fx_note} remains {vs40:+.1f}% below its {ma40_s} 40W anchor in {st_name} under wide US–Japan rate differentials. "
            f"Carry-unwind volatility tailwinds lift Layer 2 ({l2:+.0f}), but Layer 1 holds 0% in {tb:.2f}% T-Bills until FXY reclaims {ma40_s}."
        )
    if row["l1_gate"] > 0 and row["stage"] == 6:
        return (
            f"Holding above its {ma40_s} 40W anchor ({px_s}, {vs40:+.1f}%), but fast 10W momentum has rolled into {st_name} amid Layer 2 score {l2:+.0f}. "
            f"Reflexive conviction dial trims its {base_w:.1f}% base sleeve to {wt:.2f}%—hold with a strict Stage 7 exit below {ma40_s}."
        )
    if row["l1_gate"] > 0:
        tone = (
            "amplified by positive Layer 2 reflexive feedback"
            if l2 >= 20
            else ("balanced by mixed Layer 2 macro plumbing" if l2 > -20 else "tempered by Layer 2 liquidity/vol headwinds")
        )
        return (
            f"Active in {st_name} at {px_s} ({vs40:+.1f}% above {ma40_s} 40W anchor), {tone} (L2 {l2:+.0f}). "
            f"Target allocation {wt:.2f}% (vs {base_w:.1f}% base sleeve); ride trend through Stage 3 tests while {ma40_s} holds."
        )
    if row["l1_gate"] == 0 and row["stage"] == 3:
        return (
            f"Secular {st_name} at {px_s}: multi-year bull structure remains intact ({row['pct_vs_200w']:+.1f}% above rising {row['fmt_ma200']} 200W 4Y MA; {vs104:+.1f}% vs {ma104_s} 2Y MA), "
            f"shaking out weak hands {vs40:+.1f}% below its {ma40_s} 40W tactical anchor. "
            f"Systematic 40W gate holds 0% in {tb:.2f}% T-Bills (avoiding catching falling knives early) and re-enters {base_w:.1f}%+ sleeve on a confirmed reclaim of {ma40_s} + 10W SMA."
        )
    if row["l1_gate"] == 0 and row["stage"] == 6:
        return (
            f"Secular {st_name} rollover test at {px_s}: still {row['pct_vs_200w']:+.1f}% above its rising {row['fmt_ma200']} 200W secular trend ({vs104:+.1f}% vs 2Y MA), "
            f"just {vs40:+.1f}% below its {ma40_s} 40W anchor with Layer 2 at {l2:+.0f}. "
            f"Tactical gate parks this {base_w:.1f}% sleeve in {tb:.2f}% T-Bills until a Friday close reclaims {ma40_s} + 10W SMA."
        )
    sec_txt = (
        f"still {vs104:+.1f}% above its 2Y secular MA ({ma104_s})"
        if row["secular_2yr_uptrend"]
        else f"below both its 2Y ({ma104_s}, {vs104:+.1f}%) and 4Y ({row['fmt_ma200']}, {row['pct_vs_200w']:+.1f}%) secular MAs"
    )
    return (
        f"Gated to Cash in {st_name} at {px_s} ({vs40:+.1f}% vs {ma40_s} 40W anchor; {sec_txt}) with Layer 2 at {l2:+.0f}. "
        f"Target weight 0% (earning {tb:.2f}% in 3M T-Bills vs {base_w:.1f}% base sleeve) until a confirmed Friday close above {ma40_s} + 10W SMA."
    )


def run_full_soros_pipeline(
    enable_live_fetch: bool = True,
    base_scheme: str = "macro_neutral",
    stage_lens: str = "secular",
) -> dict:
    """
    Executes the complete dynamic Soros Two-Layer pipeline from historical seed + live market/on-chain sync.
    base_scheme options: 'macro_neutral' (default, zero winner bias), 'equal_weight', 'sqrt_vol', 'strategic_growth'
    stage_lens options: 'secular' (default, 104W/200W + 40W hierarchical Soros stages) or 'tactical' (40W swing only)
    """
    manifest, asset_dfs, macro_raw, extra = load_seed_and_sync_live(enable_live_fetch=enable_live_fetch)
    cm_df = extra["cm_df"]
    sync_status = extra["status"]

    macro_df = build_causal_macro_weekly(asset_dfs, macro_raw, cm_df)
    frames = {k: build_asset_weekly_frame(k, asset_dfs[k], macro_df) for k in manifest["assets"]}
    keys = list(frames.keys())

    # Backtest index uses strictly completed weekly bars with valid forward Monday-to-Monday returns
    common_idx = sorted(set().union(*(frames[k].dropna(subset=["stage", "fwd_ret"]).index for k in keys)))
    idx = pd.DatetimeIndex([d for d in common_idx if d >= pd.Timestamp("1962-10-05")])

    fwd_mat = pd.DataFrame({k: frames[k]["fwd_ret"].reindex(idx) for k in keys})
    gate_mat = pd.DataFrame({k: frames[k]["l1_gate"].reindex(idx) for k in keys})
    stage_mat = pd.DataFrame({k: frames[k]["stage"].reindex(idx) for k in keys})
    l2_mat = pd.DataFrame({k: frames[k]["l2_score"].reindex(idx) for k in keys})
    vol10_mat = pd.DataFrame({k: frames[k]["vol_10w_ann"].reindex(idx) for k in keys})
    vol40_mat = pd.DataFrame({k: frames[k]["ann_vol"].reindex(idx) for k in keys})
    cash_s = (macro_df["tbill"].reindex(idx).ffill().fillna(0.0).clip(lower=0.0) / 100.0) / 52.1775
    costs = pd.Series({k: (0.0030 if k in ("BTC", "COPPER", "ENERGY") else 0.0015) for k in keys})
    avail = (~fwd_mat.isna()).astype(float)
    breadth_s = (gate_mat * avail).sum(axis=1) / avail.sum(axis=1).replace(0, np.nan)

    def make_base_matrix(scheme: str) -> pd.DataFrame:
        if scheme == "equal_weight":
            return avail.div(avail.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        if scheme == "sqrt_vol":
            isv = avail / np.sqrt(vol40_mat.clip(lower=0.10, upper=0.80))
            return isv.div(isv.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        wt_map = STRATEGIC_GROWTH_WEIGHTS if scheme == "strategic_growth" else MACRO_NEUTRAL_WEIGHTS
        ab = avail.mul(pd.Series(wt_map), axis=1)
        return ab.div(ab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    base_ew = make_base_matrix("equal_weight")
    base_mn = make_base_matrix("macro_neutral")
    base_sg = make_base_matrix("strategic_growth")
    base_sv = make_base_matrix("sqrt_vol")
    active_base_mat = make_base_matrix(base_scheme)

    # Vectorized conviction multiplier matrix (3,350 x 14 in <5ms instead of Python date loop!)
    mult_mat = 1.0 + 0.45 * np.tanh(l2_mat.fillna(0.0) / 35.0)
    mult_mat = mult_mat.where(stage_mat != 6, np.minimum(mult_mat, 0.55))
    mult_mat = mult_mat.where(~((stage_mat == 5) & (l2_mat.fillna(0.0) < 0)), np.minimum(mult_mat, 0.75))
    vol_spike_mask = (vol40_mat > 0) & ((vol10_mat / vol40_mat) > 1.35)
    mult_mat = mult_mat.where(~vol_spike_mask, mult_mat * 0.75)

    low_breadth_rows = (breadth_s <= 0.16).fillna(False)
    non_haven_cols = [k for k in keys if k not in ("TLT", "UST10Y", "GOLD", "JPY_USD")]
    if low_breadth_rows.any():
        mult_mat.loc[low_breadth_rows, non_haven_cols] = np.minimum(mult_mat.loc[low_breadth_rows, non_haven_cols], 0.85)

    n_av_s = avail.sum(axis=1)
    cap_df = pd.DataFrame({k: SINGLE_CAPS.get(k, SINGLE_CAPS["DEFAULT"]) for k in keys}, index=idx)
    early_rows = n_av_s < 9
    if early_rows.any():
        scale_early = (10.0 / n_av_s[early_rows].replace(0, np.nan)).fillna(1.0)
        cap_df.loc[early_rows] = cap_df.loc[early_rows].mul(scale_early, axis=0).clip(upper=0.35)

    def build_l2_weights(b_mat: pd.DataFrame) -> pd.DataFrame:
        raw_w = (b_mat * gate_mat * mult_mat).clip(lower=0.0)
        raw_w = np.minimum(raw_w, cap_df)
        row_tot = raw_w.sum(axis=1)
        return raw_w.div(np.maximum(1.0, row_tot), axis=0)

    def port_ret(wm: pd.DataFrame) -> pd.Series:
        fc = fwd_mat.fillna(0.0)
        inv = wm.sum(axis=1).clip(upper=1.0)
        cw = (1.0 - inv).clip(lower=0.0)
        tc = (wm.diff().abs().fillna(wm) * costs).sum(axis=1)
        return (wm * fc).sum(axis=1) + cw * cash_s - tc

    w_l1_ew = base_ew * gate_mat
    w_l1_mn = base_mn * gate_mat
    w_l2_ew = build_l2_weights(base_ew)
    w_l2_mn = build_l2_weights(base_mn)
    w_l2_sg = build_l2_weights(base_sg)
    w_l2_active = w_l2_mn if base_scheme == "macro_neutral" else (
        w_l2_ew if base_scheme == "equal_weight" else (
            w_l2_sg if base_scheme == "strategic_growth" else build_l2_weights(base_sv)
        )
    )

    r_ew_bh = port_ret(base_ew)
    r_mn_bh = port_ret(base_mn)
    r_l1_ew = port_ret(w_l1_ew)
    r_l1_mn = port_ret(w_l1_mn)
    r_l2_ew = port_ret(w_l2_ew)
    r_l2_mn = port_ret(w_l2_mn)
    r_l2_sg = port_ret(w_l2_sg)
    r_l2_active = port_ret(w_l2_active)

    last_bt_dt = str(idx[-1].date())
    alloc_perf = {}
    for wkey, d0 in [
        ("modern_2011_now", "2011-05-01"),
        ("oos_2000_now",    "2000-01-01"),
        ("pre_1962_1999",   "1962-10-05"),
        ("full_1962_now",   "1962-10-05"),
    ]:
        d1 = "1999-12-31" if wkey == "pre_1962_1999" else last_bt_dt
        alloc_perf[wkey] = {
            "ew_bh":        calc_perf_metrics(r_ew_bh[(r_ew_bh.index >= d0) & (r_ew_bh.index <= d1)], cash_s, base_ew),
            "mn_bh":        calc_perf_metrics(r_mn_bh[(r_mn_bh.index >= d0) & (r_mn_bh.index <= d1)], cash_s, base_mn),
            "l1_ew":        calc_perf_metrics(r_l1_ew[(r_l1_ew.index >= d0) & (r_l1_ew.index <= d1)], cash_s, w_l1_ew),
            "l1_mn":        calc_perf_metrics(r_l1_mn[(r_l1_mn.index >= d0) & (r_l1_mn.index <= d1)], cash_s, w_l1_mn),
            "l2_ew":        calc_perf_metrics(r_l2_ew[(r_l2_ew.index >= d0) & (r_l2_ew.index <= d1)], cash_s, w_l2_ew),
            "l2_mn":        calc_perf_metrics(r_l2_mn[(r_l2_mn.index >= d0) & (r_l2_mn.index <= d1)], cash_s, w_l2_mn),
            "l2_sg":        calc_perf_metrics(r_l2_sg[(r_l2_sg.index >= d0) & (r_l2_sg.index <= d1)], cash_s, w_l2_sg),
        }

    # Live Readout: Separate Official Confirmed Friday Signal from Live Mid-Week Preview
    lm = macro_df.dropna(subset=["ust10y"]).iloc[-1]
    live_breadth = float(sum(1 for k in keys if frames[k].iloc[-1]["l1_gate"] > 0)) / len(keys)
    macro_snap = {
        "as_of": sync_status["latest_market_date"],
        "synced_at_utc": sync_status["synced_at_utc"],
        "cm_as_of": sync_status["cm_latest_date"],
        "ust10y": round(float(lm["ust10y"]), 2),
        "ust10y_ma26": round(float(lm["ust10y_ma26"]), 2),
        "rate_z": round(float(lm["rate_z"]), 2),
        "tbill": round(float(lm["tbill"]), 2),
        "yc_10y_3m": round(float(lm["yc_10y_3m"]), 2),
        "dxy": round(float(lm["dxy"]), 2),
        "dxy_ma26": round(float(lm["dxy_ma26"]), 2),
        "dxy_z": round(float(lm["dxy_z"]), 2),
        "credit_bullish": bool(lm["credit_z"] > 0),
        "credit_z": round(float(lm["credit_z"]), 2),
        "credit_state": "Tightening Spreads (Bullish)" if lm["credit_z"] > 0 else "Widening Spreads (Stress)",
        "vix": round(float(lm["vix"]), 2),
        "vix_ma26": round(float(lm["vix_ma26"]), 2),
        "vix_z": round(float(lm["vix_z"]), 2),
        "move": round(float(lm["move"]), 1),
        "move_z": round(float(lm["move_z"]), 2),
        "fci_risk": round(float(lm["fci_risk"]) * 100.0, 0),
        "btc_mvrv": round(float(lm["btc_mvrv"]), 2),
        "btc_mvrv_z4y": round(float(lm["btc_mvrv_z4y"]), 2) if not pd.isna(lm["btc_mvrv_z4y"]) else 0.0,
        "btc_realized_px": round(float(lm["btc_realized_px"]), 0),
        "breadth_bull_cnt": int(round(live_breadth * len(keys))),
        "breadth_total": len(keys),
        "breadth_pct": round(live_breadth * 100.0, 1),
    }

    # Base weights for live sizing under selected base_scheme
    if base_scheme == "equal_weight":
        live_base_w = {k: 1.0 / len(keys) for k in keys}
    elif base_scheme == "sqrt_vol":
        raw_sv = {k: 1.0 / math.sqrt(min(0.80, max(0.10, float(frames[k].iloc[-1]["ann_vol"])))) for k in keys}
        sv_sum = sum(raw_sv.values())
        live_base_w = {k: raw_sv[k] / sv_sum for k in keys}
    elif base_scheme == "strategic_growth":
        live_base_w = dict(STRATEGIC_GROWTH_WEIGHTS)
    else:
        live_base_w = dict(MACRO_NEUTRAL_WEIGHTS)

    live_weights = {}
    live_mults = {}
    confirmed_gates = {}
    intraweek_alerts = {}

    for k in keys:
        f_k = frames[k]
        r_live = f_k.iloc[-1]
        # Official signal uses most recent confirmed Friday bar if today is Mon-Thu
        r_conf = r_live if bool(r_live["is_confirmed_friday"]) or len(f_k) < 2 else f_k.iloc[-2]
        gate_conf = int(r_conf["l1_gate"])
        confirmed_gates[k] = gate_conf

        # Detect intra-week forming transition if Mon-Thu live gate differs from Friday confirmed gate
        gate_live_preview = int(r_live["l1_gate"])
        if not bool(r_live["is_confirmed_friday"]) and gate_live_preview != gate_conf:
            intraweek_alerts[k] = (
                "⚡ Forming Stage 1 Entry (Hold into Friday Close to Confirm)"
                if gate_live_preview == 1
                else "⚠️ Forming Stage 7 Breakdown (Watch Friday Close)"
            )
        else:
            intraweek_alerts[k] = ""

        st_k = int(r_live["stage"])
        mult = compute_conviction_mult(
            st_k, float(r_live["l2_score"]), float(r_live["vol_10w_ann"]), float(r_live["ann_vol"]), live_breadth, k
        )
        live_mults[k] = round(mult, 2)
        if gate_conf <= 0:
            live_weights[k] = 0.0
        else:
            live_weights[k] = min(SINGLE_CAPS.get(k, SINGLE_CAPS["DEFAULT"]), live_base_w[k] * mult)

    tot_w = sum(live_weights.values())
    if tot_w > 1.0:
        for k in live_weights:
            live_weights[k] /= tot_w

    live_assets: List[dict] = []
    for k in keys:
        meta = manifest["assets"][k]
        f_k = frames[k]
        r = f_k.iloc[-1]
        st_tac_num = int(r["stage_tactical"])
        st_sec_num = int(r["stage_secular"])
        st_num = st_sec_num if stage_lens == "secular" else st_tac_num
        dd_52 = float(r["dd_52w"]) * 100.0
        yrs_hist = round((f_k.index[-1] - f_k.index[0]).days / 365.25, 1)
        ma200_val = float(r["px_ma_200w"]) if not pd.isna(r["px_ma_200w"]) else float(r["px_ma_104w"])
        vs200_val = float(r["pct_vs_200w"]) if not pd.isna(r["pct_vs_200w"]) else float(r["pct_vs_104w"])
        row_dict = {
            "key": k,
            "short": meta["short"],
            "name": meta["name"],
            "category": meta["category"],
            "etf": LIVE_ASSET_TICKERS[k]["etf"],
            "unit": meta["unit"],
            "history_years": yrs_hist,
            "price": round(float(r["px_close"]), 2 if r["px_close"] >= 10 else 4),
            "ma_10w": round(float(r["px_ma_fast"]), 2 if r["px_ma_fast"] >= 10 else 4),
            "ma_40w": round(float(r["px_ma_slow"]), 2 if r["px_ma_slow"] >= 10 else 4),
            "ma_104w": round(float(r["px_ma_104w"]), 2 if r["px_ma_104w"] >= 10 else 4),
            "ma_200w": round(ma200_val, 2 if ma200_val >= 10 else 4),
            "fmt_price": fmt_price(float(r["px_close"]), meta["unit"]),
            "fmt_ma10": fmt_price(float(r["px_ma_fast"]), meta["unit"]),
            "fmt_ma40": fmt_price(float(r["px_ma_slow"]), meta["unit"]),
            "fmt_ma104": fmt_price(float(r["px_ma_104w"]), meta["unit"]),
            "fmt_ma200": fmt_price(ma200_val, meta["unit"]),
            "aux_usdjpy": round(float(r["aux_usdjpy"]), 2) if "aux_usdjpy" in r and not pd.isna(r["aux_usdjpy"]) else None,
            "pct_vs_10w": round(float(r["pct_vs_10w"]), 2),
            "pct_vs_40w": round(float(r["pct_vs_40w"]), 2),
            "pct_vs_104w": round(float(r["pct_vs_104w"]), 2),
            "pct_vs_200w": round(vs200_val, 2),
            "secular_2yr_uptrend": bool(r["tr_close"] >= r["ma_104w"]),
            "secular_4yr_uptrend": bool(not pd.isna(r["ma_200w"]) and r["tr_close"] >= r["ma_200w"]),
            "gap_sigma": round(float(r["gap_sigma"]), 2),
            "gap_104w_sigma": round(float(r["gap_104w_sigma"]), 2),
            "rsi_14w": round(float(r["rsi_14w"]), 1),
            "ann_vol_pct": round(float(r["ann_vol"]) * 100.0, 1),
            "dd_52w_pct": round(dd_52, 1),
            "stage": st_num,
            "stage_secular": st_sec_num,
            "stage_tactical": st_tac_num,
            "stage_short": STAGE_META[st_num]["short"],
            "stage_name": STAGE_META[st_num]["name"],
            "stage_color": STAGE_META[st_num]["color"],
            "l1_gate": confirmed_gates[k],
            "is_confirmed_friday": bool(r["is_confirmed_friday"]),
            "intraweek_alert": intraweek_alerts[k],
            "p1_liq": round(float(r["p1_liq"]) * 100.0, 0),
            "p2_vol": round(float(r["p2_vol"]) * 100.0, 0),
            "p3_val": round(float(r["p3_val"]) * 100.0, 0),
            "reflexive_regime": str(r["reflexive_regime"]),
            "l2_score": round(float(r["l2_score"]), 1),
            "l2_mult": live_mults[k],
            "base_wt_pct": round(live_base_w[k] * 100.0, 2),
            "target_wt_pct": round(live_weights[k] * 100.0, 2),
        }
        row_dict["summary"] = build_dynamic_asset_narrative(k, row_dict, macro_snap)
        live_assets.append(row_dict)

    live_assets_sorted = sorted(live_assets, key=lambda x: (-x["target_wt_pct"], x["stage"], -x["pct_vs_40w"]))

    return {
        "sync_status": sync_status,
        "macro": macro_snap,
        "macro_df": macro_df,
        "frames": frames,
        "manifest": manifest,
        "base_scheme": base_scheme,
        "cash_target_pct": round((1.0 - sum(live_weights.values())) * 100.0, 2),
        "active_risk_pct": round(sum(live_weights.values()) * 100.0, 2),
        "live_assets": live_assets_sorted,
        "alloc_perf": alloc_perf,
        "portfolio_returns": {
            "ew_bh": r_ew_bh,
            "mn_bh": r_mn_bh,
            "l1_ew": r_l1_ew,
            "l1_mn": r_l1_mn,
            "l2_ew": r_l2_ew,
            "l2_mn": r_l2_mn,
            "l2_sg": r_l2_sg,
            "l2_active": r_l2_active,
            "cash": cash_s,
            "breadth": breadth_s,
        },
        "weights_active": w_l2_active,
    }
