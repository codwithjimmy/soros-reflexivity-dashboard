"""
Soros Triple-Lock Convexity & Baton-Handoff Option Spread Scanner (`soros_option_scanner.py`).

Evaluates all 14 global macro sleeves for asymmetric, defined-risk 60-90 DTE option debit spreads
funded strictly out of the portfolio's risk-free 3M T-Bill interest budget:
- Lock 1 (Sigma Stretch): Requires a statistical rubber-band extreme (|z| >= 1.35σ across asset 40W/104W vol-adjusted gap,
  BTC 4Y MVRV z-score, DXY/10Y macro liquidity choke, or WTI-vs-XLE cross-market divergence).
- Lock 2 (News-vs.-Price Inflection): Waits for bad news to stop pushing price down ("Bullish Surviving Test")
  at bottoms, or good news to fail to lift price ("Bearish News/Crude Failure") at Stage 5/6 tops.
- Lock 3 (Volatility-Smart 75-DTE Debit Spread): Uses Black-Scholes pricing on real US-listed optionable ETFs
  (`IBIT`, `SPY`, `QQQ`, `SMH`, `IWM`, `GLD`, `FCX`, `XLE`, `IEF`, `TLT`, `HYG`, `EWJ`, `FXI`, `FXY`)
  to structure a Call Spread (capping short strike near the 40W Moving Average "Baton Handoff" where the 95% Core
  sleeve flips IN) or Put Spread targeting a 3.0x to 5.0x payoff-to-debit ratio.
"""
from __future__ import annotations

import math
import socket
from typing import Dict, List

import numpy as np
import pandas as pd

# Exact liquid US-listed optionable ETF/proxy tickers for real brokerage execution
OPTION_ETF_MAP: Dict[str, dict] = {
    "BTC":       {"opt_tkr": "IBIT", "label": "iShares Bitcoin ETF (IBIT)",        "fallback_ratio": 1.0 / 1752.0},
    "SP500":     {"opt_tkr": "SPY",  "label": "SPDR S&P 500 ETF (SPY)",            "fallback_ratio": 0.10},
    "NASDAQ":    {"opt_tkr": "QQQ",  "label": "Invesco QQQ Trust (QQQ)",           "fallback_ratio": 1.0},
    "SEMIS":     {"opt_tkr": "SMH",  "label": "VanEck Semiconductor ETF (SMH)",    "fallback_ratio": 1.0},
    "RUT":       {"opt_tkr": "IWM",  "label": "iShares Russell 2000 ETF (IWM)",    "fallback_ratio": 1.0},
    "GOLD":      {"opt_tkr": "GLD",  "label": "SPDR Gold Shares (GLD)",            "fallback_ratio": 0.0922},
    "COPPER":    {"opt_tkr": "FCX",  "label": "Freeport-McMoRan Copper Opt (FCX)", "fallback_ratio": 8.20},
    "ENERGY":    {"opt_tkr": "XLE",  "label": "Energy Select Sector SPDR (XLE)",   "fallback_ratio": 1.0},
    "UST10Y":    {"opt_tkr": "IEF",  "label": "iShares 7-10Y Treasury ETF (IEF)",  "fallback_ratio": 1.0},
    "TLT":       {"opt_tkr": "TLT",  "label": "iShares 20+Y Treasury ETF (TLT)",   "fallback_ratio": 1.0},
    "HY_CREDIT": {"opt_tkr": "HYG",  "label": "iShares High Yield Bond ETF (HYG)", "fallback_ratio": 1.0},
    "NIKKEI":    {"opt_tkr": "EWJ",  "label": "iShares MSCI Japan ETF (EWJ)",      "fallback_ratio": 0.00125},
    "CHINA_HSI": {"opt_tkr": "FXI",  "label": "iShares China Large-Cap ETF (FXI)", "fallback_ratio": 0.00145},
    "JPY_USD":   {"opt_tkr": "FXY",  "label": "Invesco Japanese Yen ETF (FXY)",    "fallback_ratio": 1.0},
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_price(spot: float, strike: float, t_yr: float, r: float, sigma: float) -> float:
    if t_yr <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return max(0.0, spot - strike)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_yr) / (sigma * math.sqrt(t_yr))
    d2 = d1 - sigma * math.sqrt(t_yr)
    return spot * _norm_cdf(d1) - strike * math.exp(-r * t_yr) * _norm_cdf(d2)


def bs_put_price(spot: float, strike: float, t_yr: float, r: float, sigma: float) -> float:
    if t_yr <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return max(0.0, strike - spot)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_yr) / (sigma * math.sqrt(t_yr))
    d2 = d1 - sigma * math.sqrt(t_yr)
    return strike * math.exp(-r * t_yr) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def _strike_step(px: float) -> float:
    if px < 35:
        return 0.5
    if px < 160:
        return 1.0
    if px < 320:
        return 2.0
    return 5.0


def _round_strike(px: float, step: float) -> float:
    return round(round(px / step) * step, 2)


def _fetch_live_option_etf_stats() -> Dict[str, dict]:
    """Fetch 1Y daily bars for all 14 optionable US ETFs to get exact ETF Spot, 200D (40W) SMA & Realized Vol."""
    try:
        socket.getaddrinfo("query1.finance.yahoo.com", 443)
    except OSError:
        return {}

    try:
        import yfinance as yf
        tkrs = sorted({v["opt_tkr"] for v in OPTION_ETF_MAP.values()})
        df = yf.download(tkrs, period="1y", interval="1d", progress=False, auto_adjust=False, threads=True)
        if df is None or df.empty:
            return {}

        out: Dict[str, dict] = {}
        close_df = df["Close"] if isinstance(df.columns, pd.MultiIndex) and "Close" in df.columns.get_level_values(0) else df
        for tkr in tkrs:
            if tkr not in close_df.columns:
                continue
            s = close_df[tkr].dropna()
            if len(s) < 30:
                continue
            spot = float(s.iloc[-1])
            ma200 = float(s.tail(min(200, len(s))).mean())
            rets = np.log(s / s.shift(1)).dropna()
            vol20 = float(rets.tail(20).std() * math.sqrt(252)) if len(rets) >= 20 else 0.25
            vol60 = float(rets.tail(60).std() * math.sqrt(252)) if len(rets) >= 60 else vol20
            out[tkr] = {
                "spot": round(spot, 2),
                "ma40_etf": round(ma200, 2),
                "realized_vol": max(0.08, max(vol20, vol60)),
            }
        return out
    except Exception:
        return {}


def _optimize_call_spread(
    spot: float, ma40_etf: float, r: float, iv: float, max_debit_sh: float = 5.50, dte: int = 75
) -> dict:
    """Find a clean 75-DTE Bull Call Debit Spread targeting 3.0x–5.0x max return within the per-contract debit cap."""
    step = _strike_step(spot)
    t_yr = dte / 365.0

    raw_target = ma40_etf
    baton_note = "Exact 40W MA Baton Handoff"
    if raw_target < spot * 1.045:
        raw_target = spot * 1.075
        baton_note = "Extended +7.5% above tight 40W MA"
    elif raw_target > spot * 1.45:
        raw_target = min(ma40_etf, spot * 1.45)
        baton_note = "Waypointed toward deep 40W MA"

    k_short_anchor = max(_round_strike(spot + 2 * step, step), _round_strike(raw_target, step))

    best = None
    best_score = 999.0
    # Allow k_short at the 40W anchor first, or stepped slightly closer on high-dollar ETFs so 1 contract fits budget
    max_width_for_budget = max(2 * step, max_debit_sh * 4.6)
    k_short_candidates = [k_short_anchor]
    if (k_short_anchor - spot) > max_width_for_budget:
        waypoint = max(_round_strike(spot + 2 * step, step), _round_strike(spot + max_width_for_budget * 1.15, step))
        if waypoint < k_short_anchor:
            k_short_candidates.append(waypoint)

    for k_short in k_short_candidates:
        k_cur = _round_strike(spot * 0.985, step)
        while k_cur <= k_short - 2 * step:
            c_long = bs_call_price(spot, k_cur, t_yr, r, iv)
            c_short = bs_call_price(spot, k_short, t_yr, r, iv)
            debit = max(0.05, c_long - c_short)
            width = k_short - k_cur
            mult = width / debit
            otm_pct = max(0.0, (k_cur / spot - 1.0) * 100.0)
            over_budget_pen = max(0.0, (debit - max_debit_sh) / max(1.0, max_debit_sh)) * 3.5
            waypoint_pen = 0.25 if k_short != k_short_anchor else 0.0
            penalty = abs(mult - 3.9) + (0.09 * otm_pct) + over_budget_pen + waypoint_pen
            if 2.9 <= mult <= 5.4 and penalty < best_score:
                best_score = penalty
                note = baton_note if k_short == k_short_anchor else f"Budget-sized waypoint toward ${ma40_etf:g} 40W MA"
                best = (k_cur, k_short, debit, width, mult, note)
            k_cur = round(k_cur + step, 2)

    if best is None:
        k_long = _round_strike(spot * 1.01, step)
        k_short = max(round(k_long + 2 * step, 2), _round_strike(min(k_short_anchor, k_long + max_width_for_budget), step))
        debit = max(0.05, bs_call_price(spot, k_long, t_yr, r, iv) - bs_call_price(spot, k_short, t_yr, r, iv))
        width = k_short - k_long
        mult = width / debit
        best = (k_long, k_short, debit, width, mult, baton_note)

    k_l, k_s, deb, wid, mlt, b_note = best
    return {
        "direction": "BULL CALL SPREAD",
        "k_long": k_l,
        "k_short": k_s,
        "debit": round(deb, 2),
        "width": round(wid, 2),
        "max_profit_per_sh": round(wid - deb, 2),
        "payout_mult": round(mlt, 2),
        "breakeven": round(k_l + deb, 2),
        "dte": dte,
        "iv_pct": round(iv * 100.0, 1),
        "baton_note": b_note,
        "ticket_str": f"Buy ${k_l:g} Call / Sell ${k_s:g} Call ({dte} DTE)",
    }


def _optimize_put_spread(spot: float, ma40_etf: float, r: float, iv: float, dte: int = 75) -> dict:
    """Find a clean 75-DTE Bear Put Debit Spread for Stage 5/6 exhaustion targeting 3.0x–5.0x max return."""
    step = _strike_step(spot)
    t_yr = dte / 365.0

    # Test short strikes ~8% to ~15% below spot (breaking cleanly below the 40W MA) so k_long stays near ATM
    base_dn = min(ma40_etf * 0.93, spot * (1.0 - max(0.09, 0.85 * iv * math.sqrt(t_yr))))
    k_short_base = min(_round_strike(spot - 3 * step, step), _round_strike(base_dn, step))
    k_short_candidates = sorted(
        {k_short_base, round(k_short_base - 2 * step, 2), round(k_short_base - 4 * step, 2)}, reverse=True
    )

    best = None
    best_score = 999.0
    for k_short in k_short_candidates:
        if k_short <= step:
            continue
        k_cur = _round_strike(spot * 1.005, step)
        while k_cur >= max(k_short + 2 * step, spot * 0.94):
            p_long = bs_put_price(spot, k_cur, t_yr, r, iv)
            p_short = bs_put_price(spot, k_short, t_yr, r, iv)
            debit = max(0.05, p_long - p_short)
            width = k_cur - k_short
            mult = width / debit
            otm_pct = max(0.0, (1.0 - k_cur / spot) * 100.0)
            over_pen = max(0.0, (debit - 5.50) / 5.50) * 3.0
            penalty = abs(mult - 3.8) + (0.20 * otm_pct) + over_pen
            if 2.9 <= mult <= 5.4 and penalty < best_score:
                best_score = penalty
                best = (k_cur, k_short, debit, width, mult)
            k_cur = round(k_cur - step, 2)

    if best is None:
        k_long = _round_strike(spot * 0.985, step)
        k_short = min(round(k_long - 3 * step, 2), _round_strike(spot * 0.88, step))
        debit = max(0.05, bs_put_price(spot, k_long, t_yr, r, iv) - bs_put_price(spot, k_short, t_yr, r, iv))
        width = k_long - k_short
        mult = width / debit
        best = (k_long, k_short, debit, width, mult)

    k_l, k_s, deb, wid, mlt = best
    return {
        "direction": "BEAR PUT SPREAD",
        "k_long": k_l,
        "k_short": k_s,
        "debit": round(deb, 2),
        "width": round(wid, 2),
        "max_profit_per_sh": round(wid - deb, 2),
        "payout_mult": round(mlt, 2),
        "breakeven": round(k_l - deb, 2),
        "dte": dte,
        "iv_pct": round(iv * 100.0, 1),
        "baton_note": f"Breaks ${ma40_etf:g} 40W Gate (Core exits to Cash)",
        "ticket_str": f"Buy ${k_l:g} Put / Sell ${k_s:g} Put ({dte} DTE)",
    }


def scan_triple_lock_options(
    live_assets: List[dict],
    macro: dict,
    l3: dict,
    portfolio_usd: float = 100_000.0,
    cash_pct: float = 95.0,
) -> dict:
    """
    Master Triple-Lock Option Scanner across all 14 macro assets.
    Returns portfolio T-Bill yield budget stats + ranked setup cards (`3/3 ACTIONABLE`, `2/3 STALKING`, `1/3` / `0/3`).
    """
    etf_live = _fetch_live_option_etf_stats()
    asset_news = l3.get("asset_news", {})
    plumbing = l3.get("plumbing", {})
    oil_div = plumbing.get("oil_divergence", {})

    r_free = max(0.01, float(macro.get("tbill", 4.2)) / 100.0)
    vix_lvl = float(macro.get("vix", 20.0))
    iv_regime_mult = min(1.35, max(1.05, (vix_lvl / 18.0) * 1.08))

    annual_tbill_yield_usd = portfolio_usd * (cash_pct / 100.0) * r_free
    per_trade_risk_cap_usd = max(150.0, round(min(portfolio_usd * 0.005, annual_tbill_yield_usd / 6.0), 0))

    setups: List[dict] = []

    for a in live_assets:
        key = a["key"]
        opt_cfg = OPTION_ETF_MAP[key]
        opt_tkr = opt_cfg["opt_tkr"]

        if opt_tkr in etf_live:
            spot = etf_live[opt_tkr]["spot"]
            ma40_etf = etf_live[opt_tkr]["ma40_etf"]
            base_vol = etf_live[opt_tkr]["realized_vol"]
        else:
            ratio = opt_cfg["fallback_ratio"]
            spot = round(float(a["price"]) * ratio, 2)
            ma40_etf = round(float(a["ma_40w"]) * ratio, 2)
            base_vol = max(0.10, float(a["ann_vol_pct"]) / 100.0)

        iv_est = min(0.95, max(0.10, base_vol * iv_regime_mult))
        an = asset_news.get(key, {})
        badge = an.get("badge", "⚖️ Confirming Tape")
        sent = float(an.get("sentiment", 0.0))
        ret_5d = float(an.get("ret_5d", 0.0))
        ret_20d = float(an.get("ret_20d", 0.0))

        gate = int(a["l1_gate"])
        stage = int(a["stage"])
        gap_sig = float(a.get("gap_sigma", 0.0))
        gap_104_sig = float(a.get("gap_104w_sigma", 0.0))

        # Determine Bullish Bottom vs Bearish Stage 5/6 Exhaustion candidate
        is_bearish_candidate = (gate == 1 and stage in (5, 6)) or (
            key == "ENERGY" and gate == 1 and bool(oil_div.get("diverging"))
        )

        if gate == 1 and not is_bearish_candidate:
            # Healthy Stage 1-4 active core trend — no inflection option needed
            continue

        if not is_bearish_candidate:
            # --- BULLISH BOTTOM CALL SPREAD EVALUATION ---
            sigma_candidates = [(abs(gap_sig), f"Price {gap_sig:+.2f}σ vs 40W")]
            if gap_104_sig < -1.0:
                sigma_candidates.append((abs(gap_104_sig), f"2Y Stretch {gap_104_sig:+.2f}σ"))
            if key == "BTC":
                mvrv_z = float(macro.get("btc_mvrv_z4y", 0.0))
                sigma_candidates.append((abs(mvrv_z), f"On-Chain MVRV {macro.get('btc_mvrv', 1.0):.2f}× ({mvrv_z:+.2f}σ)"))
            if key in ("GOLD", "TLT", "UST10Y", "JPY_USD"):
                dxy_z = float(macro.get("dxy_z", 0.0))
                rate_z = float(macro.get("rate_z", 0.0))
                if dxy_z <= -1.65:
                    sigma_candidates.append((abs(dxy_z), f"DXY Liquidity Stretch {dxy_z:+.2f}σ"))
                if rate_z <= -1.30:
                    sigma_candidates.append((abs(rate_z), f"10Y Rate Chokehold {rate_z:+.2f}σ ({macro.get('ust10y'):.2f}%)"))

            best_sig_mag, best_sig_label = max(sigma_candidates, key=lambda x: x[0])
            lock1_open = best_sig_mag >= 1.50

            # Lock 2: Bad news no longer pushing price down ("Bullish Surviving Test")
            if "Bullish Surviving Test" in badge and lock1_open:
                lock2_state = "open"
                lock2_label = f"✅ Confirmed ({ret_5d:+.1f}% 5D vs {sent:+.2f} news)"
                trigger_needed = f"ACTIVE NOW — Price rising ({ret_5d:+.1f}% 5D) despite skeptical news ({sent:+.2f})."
            elif lock1_open and ret_5d > -3.5:
                lock2_state = "stalking"
                lock2_label = f"🟡 Stalking Floor ({ret_5d:+.1f}% 5D)"
                if key in ("GOLD", "TLT", "UST10Y", "JPY_USD"):
                    trigger_needed = f"Wait for {opt_tkr} to close GREEN on hawkish Fed/rate news while holding above ${spot * 0.985:.2f}."
                else:
                    trigger_needed = f"Wait for {opt_tkr} to hold 5D low (${spot * 0.98:.2f}) and close green on negative headlines."
            else:
                lock2_state = "locked"
                lock2_label = f"🔒 Knife Falling ({ret_5d:+.1f}% 5D)" if lock1_open else f"🔒 Not Stretched ({best_sig_mag:.2f}σ)"
                if key == "BTC":
                    trigger_needed = (
                        f"Knife still settling ({ret_5d:+.1f}% 5D). Wait for {opt_tkr} to hold ${spot * 0.97:.2f} "
                        f"through FUD headlines and reclaim ~$30 (BTC Realized Px ${macro.get('btc_realized_px', 52400):,.0f})."
                    )
                else:
                    trigger_needed = f"Wait for >=1.50σ stretch + green daily close on bad news before entering {opt_tkr}."

            max_deb_sh = max(1.50, (per_trade_risk_cap_usd * 1.15) / 100.0)
            spread = _optimize_call_spread(spot, ma40_etf, r_free, iv_est, max_debit_sh=max_deb_sh, dte=75)

        else:
            # --- BEARISH TOP PUT SPREAD EVALUATION (Stage 5/6 Exhaustion) ---
            sigma_candidates = [(abs(gap_104_sig), f"2Y Secular Stretch {gap_104_sig:+.2f}σ")]
            if key == "ENERGY" and oil_div.get("wti_20d_pct") is not None:
                w20 = float(oil_div.get("wti_20d_pct", 0.0))
                x20 = float(oil_div.get("xle_20d_pct", 0.0))
                div_gap = max(0.0, x20 - w20)
                sigma_candidates.append((div_gap / 5.0, f"WTI vs XLE Gap {div_gap:+.1f}% (WTI 20D {w20:+.1f}%)"))
            best_sig_mag, best_sig_label = max(sigma_candidates, key=lambda x: x[0])
            lock1_open = best_sig_mag >= 1.35

            if ("Bearish News" in badge or bool(oil_div.get("diverging"))) and lock1_open:
                lock2_state = "open"
                lock2_label = "✅ Bearish Divergence Confirmed"
                trigger_needed = (
                    f"ACTIVE NOW — {badge}: underlying commodity/news failing while {opt_tkr} lags in {a['stage_short']}."
                )
            elif lock1_open:
                lock2_state = "stalking"
                lock2_label = "🟡 Watch Failed Rally"
                trigger_needed = f"Wait for {opt_tkr} to close red on bullish headlines in {a['stage_short']}."
            else:
                lock2_state = "locked"
                lock2_label = "🔒 Trend Intact"
                trigger_needed = "No bearish exhaustion lock."

            spread = _optimize_put_spread(spot, ma40_etf, r_free, iv_est, dte=75)

        lock3_open = spread["payout_mult"] >= 2.85
        locks_count = int(lock1_open) + (1 if lock2_state == "open" else 0) + int(lock3_open)

        if lock1_open and lock2_state == "open" and lock3_open:
            status_tier = "actionable"
            status_badge = "🟢 3/3 TRIPLE-LOCK ACTIVE"
            sort_rank = 0
        elif lock1_open and lock2_state == "stalking" and lock3_open:
            status_tier = "stalking"
            status_badge = "🟡 2/3 STALKING TRIGGER"
            sort_rank = 1
        elif lock1_open and lock3_open:
            status_tier = "coiled_knife"
            status_badge = "🟠 2/3 COILED (WAIT FOR FLOOR)"
            sort_rank = 2
        else:
            status_tier = "dormant"
            status_badge = f"⚪ {locks_count}/3 DORMANT"
            sort_rank = 3

        cost_per_contract = max(10.0, spread["debit"] * 100.0)
        contracts = max(1, int(per_trade_risk_cap_usd // cost_per_contract))
        total_risk_usd = round(contracts * cost_per_contract, 0)
        total_max_value_usd = round(contracts * spread["width"] * 100.0, 0)
        total_net_profit_usd = round(total_max_value_usd - total_risk_usd, 0)

        setups.append({
            "key": key,
            "short": a["short"],
            "name": a["name"],
            "opt_tkr": opt_tkr,
            "opt_label": opt_cfg["label"],
            "stage_short": a["stage_short"],
            "spot": spot,
            "ma40_etf": ma40_etf,
            "gap_to_40w_pct": round((ma40_etf / spot - 1.0) * 100.0, 1) if spot > 0 else 0.0,
            "status_tier": status_tier,
            "status_badge": status_badge,
            "sort_rank": sort_rank,
            "locks_count": locks_count,
            "lock1_open": lock1_open,
            "lock1_sigma": round(best_sig_mag, 2),
            "lock1_label": ("✅ " if lock1_open else "🔒 ") + best_sig_label,
            "lock2_state": lock2_state,
            "lock2_label": lock2_label,
            "lock3_open": lock3_open,
            "lock3_label": f"{'✅' if lock3_open else '🔒'} {spread['payout_mult']:.1f}× ({spread['iv_pct']:.0f}% IV)",
            "trigger_needed": trigger_needed,
            "spread": spread,
            "contracts": contracts,
            "total_risk_usd": total_risk_usd,
            "total_risk_pct": round((total_risk_usd / portfolio_usd) * 100.0, 2),
            "total_max_value_usd": total_max_value_usd,
            "total_net_profit_usd": total_net_profit_usd,
        })

    setups.sort(key=lambda x: (x["sort_rank"], -x["lock1_sigma"]))

    return {
        "annual_tbill_yield_usd": round(annual_tbill_yield_usd, 0),
        "quarterly_tbill_yield_usd": round(annual_tbill_yield_usd / 4.0, 0),
        "per_trade_risk_cap_usd": per_trade_risk_cap_usd,
        "actionable_count": sum(1 for s in setups if s["status_tier"] == "actionable"),
        "stalking_count": sum(1 for s in setups if s["status_tier"] in ("stalking", "coiled_knife")),
        "setups": setups,
    }
