"""
Sorosian Reflexivity Cycle & Two-Layer Macro Allocator — Self-Updating Streamlit App (`app.py`).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from soros_engine import (
    STAGE_META,
    calc_perf_metrics,
    run_full_soros_pipeline,
)
from soros_news_layer3 import fetch_layer3_soros_intelligence
from soros_option_scanner import scan_triple_lock_options
from daily_soros_cio import (
    generate_and_save_daily_soros_memo,
    get_secret,
    load_latest_memo,
    load_memo_history,
)

st.set_page_config(
    page_title="Soros Reflexivity Cycle & L2 Macro Allocator",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for institutional card polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px; }
    .soros-banner {
        background: linear-gradient(135deg, rgba(19,27,46,0.96), rgba(15,23,42,0.92));
        border: 1px solid rgba(56,189,248,0.28);
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .asset-card {
        background: rgba(19,27,46,0.82);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=1800, show_spinner="Syncing live Yahoo Finance & CoinMetrics On-Chain feeds...")
def load_cached_pipeline(base_scheme: str, stage_lens: str = "secular", live_fetch: bool = True) -> dict:
    return run_full_soros_pipeline(enable_live_fetch=live_fetch, base_scheme=base_scheme, stage_lens=stage_lens)


@st.cache_data(ttl=14400, show_spinner="Reading StockData.org entity sentiment, headlines & shadow-credit plumbing...")
def load_cached_layer3(live_assets: list, macro: dict) -> dict:
    return fetch_layer3_soros_intelligence(live_assets, macro)


@st.cache_data(ttl=3600, show_spinner="Pricing 75-DTE Triple-Lock Option Spreads & 40W Baton Handoffs...")
def load_cached_options(live_assets: list, macro: dict, l3: dict, portfolio_usd: float, cash_pct: float) -> dict:
    return scan_triple_lock_options(live_assets, macro, l3, portfolio_usd=portfolio_usd, cash_pct=cash_pct)


SCHEME_LABELS = {
    "macro_neutral": "Macro-Neutral Structural (Zero Winner Hindsight)",
    "equal_weight": "Pure Equal-Weight 1/N (Zero Parameters)",
    "strategic_growth": "Growth-Tilted Strategic Sleeves",
    "sqrt_vol": "Causal 1/√Vol Risk-Tempered Parity",
}

LENS_LABELS = {
    "secular": "Hierarchical Secular (104W/200W + 40W)",
    "tactical": "Tactical Swing Only (40W Anchor)",
}

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("### 🔄 Live Reflexivity Engine")
    st.caption("Self-updates automatically every 30 min from Yahoo Finance + CoinMetrics v4 On-Chain API.")

    if st.button("⚡ Sync Live Market Data Now", type="primary", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    auto_stream = st.toggle("Auto-refresh browser every 15 min", value=False)

    st.divider()
    st.markdown("### ⚖️ Cycle Lens & Sizing")
    selected_lens = st.selectbox(
        "Cycle Stage Lens",
        options=list(LENS_LABELS.keys()),
        format_func=lambda k: LENS_LABELS[k],
        index=0,
        help=(
            "Hierarchical Secular checks 2Y (104W) & 4Y (200W) secular trends so a 15–30% shakeout inside a rising multi-year bull "
            "(like Gold, Copper, or Semis) is classified as a Secular Stage 3 Secondary Test rather than mislabeled a Stage 8 Bust—while "
            "keeping the 40W Tactical Execution Gate intact."
        ),
    )
    selected_scheme = st.selectbox(
        "Base Sleeve Methodology",
        options=list(SCHEME_LABELS.keys()),
        format_func=lambda k: SCHEME_LABELS[k],
        index=0,
        help=(
            "Macro-Neutral treats all 6 global equity indices equally (6.67% each), all 3 commodities equally (8% each), "
            "all 4 defensive rate/credit/FX sleeves equally (7% each), and BTC at 8%—eliminating 2026 winner hindsight."
        ),
    )

    portfolio_usd = st.number_input(
        "Portfolio Capital ($ USD)",
        min_value=1000,
        max_value=100_000_000,
        value=100_000,
        step=10_000,
        format="%d",
    )

    st.divider()
    st.markdown("### 🧭 Gate vs. Dial Architecture")
    st.caption(
        "**Layer 1 (Price/Vol Spine)** = Binary Gate (`IN` above 40W SMA vs `OUT` in 3M T-Bills). Never fights the tape.\n\n"
        "**Layer 2 (Soros Reflexive Engine)** = Continuous Conviction Dial (`0.42×` to `1.45×`) driven by causal rolling z-scores of Credit/Rates/DXY, VIX/MOVE, and Orthogonal 2Y (`104W`) Stretch + BTC On-Chain `MVRV`.\n\n"
        "**Layer 3 (Live News-vs.-Price Divergence)** = StockData.org entity sentiment + Yahoo Finance wire + Shadow Credit (`BIZD`), Crude-vs-`XLE`, and `MSTR`-vs-`BTC` monitors (kept strictly out of historical backtest weights)."
    )


def render_dashboard_body():
    data = load_cached_pipeline(selected_scheme, stage_lens=selected_lens, live_fetch=True)
    sync = data["sync_status"]
    macro = data["macro"]
    live_assets = data["live_assets"]
    cash_pct = data["cash_target_pct"]
    risk_pct = data["active_risk_pct"]
    l3 = load_cached_layer3(live_assets, macro)
    asset_news = l3.get("asset_news", {})
    opt_scan = load_cached_options(live_assets, macro, l3, float(portfolio_usd), cash_pct)

    # Header Row
    c_title, c_badge = st.columns([3.0, 1.5])
    with c_title:
        st.markdown("## Sorosian Reflexivity Cycle & Three-Layer Macro Allocator")
    with c_badge:
        status_icon = "🟢 Live Synced" if sync["live_synced"] else "🟡 Offline Seed Fallback"
        sd_tag = f"StockData ({l3['stockdata_calls']} batches)" if l3.get("stockdata_active") else "YF Wire"
        st.caption(
            f"**{status_icon}** · Market: `{macro['as_of']}` · News: `{sd_tag}`  \n"
            f"Synced: `{macro['synced_at_utc']}` · On-Chain: `{macro['cm_as_of']}`"
        )

    # Top Action Callout Banner
    active_list = [a for a in live_assets if a["target_wt_pct"] > 0]
    active_desc = (
        ", ".join(f"<b>{a['short']} ({a['etf']}: {a['target_wt_pct']:.2f}% / ${portfolio_usd * a['target_wt_pct'] / 100:,.0f})</b>" for a in active_list)
        if active_list
        else "<b>None (0% Risk Assets)</b>"
    )
    tlt_row = next(a for a in live_assets if a["key"] == "TLT")
    btc_row = next(a for a in live_assets if a["key"] == "BTC")

    st.markdown(
        f"""
        <div class="soros-banner">
            <div style="font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; color:#38bdf8; font-weight:700;">
                Live Recommended Portfolio Action · {SCHEME_LABELS[selected_scheme]}
            </div>
            <div style="font-size:1.18rem; font-weight:700; margin:0.25rem 0 0.4rem 0; color:#f8fafc;">
                Hold {cash_pct:.2f}% (${portfolio_usd * cash_pct / 100:,.0f}) in 3M US T-Bills (SGOV / BIL @ {macro['tbill']:.2f}%) &nbsp;+&nbsp; {risk_pct:.2f}% Active Trend: {active_desc}
            </div>
            <div style="font-size:0.92rem; color:#cbd5e1; line-height:1.5;">
                <b>Why Cash over TLT right now:</b> Only <b>{macro['breadth_bull_cnt']} of {macro['breadth_total']}</b> standard macro assets hold above their 40W anchors.
                Because 10Y Treasury yields sit at <b>{macro['ust10y']:.2f}%</b> (z = {-macro['rate_z']:+.2f}σ tightening) with <b>DXY at {macro['dxy']:.2f}</b>,
                <b>TLT ({tlt_row['fmt_price']} vs {tlt_row['fmt_ma40']} 40W MA)</b> is also gated out in {tlt_row['stage_short']}—making zero-duration 3M T-Bills superior to long bonds.
                Meanwhile, <b>Bitcoin ({btc_row['fmt_price']})</b> remains gated at <b>0%</b> below its {btc_row['fmt_ma40']} 40W MA, while live CoinMetrics <b>MVRV = {macro['btc_mvrv']:.2f}×</b>
                (vs <b>${macro['btc_realized_px']:,.0f}</b> Realized Price, 4Y z = {macro['btc_mvrv_z4y']:+.2f}σ) signals deep Stage 8 value building for the next Stage 1 reclaim.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5 KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Cash / 3M T-Bills (SGOV)",
        f"{cash_pct:.2f}%",
        f"${portfolio_usd * cash_pct / 100:,.0f} @ {macro['tbill']:.2f}% yield",
    )
    k2.metric(
        "Active Trend Allocation",
        f"{risk_pct:.2f}%",
        f"${portfolio_usd * risk_pct / 100:,.0f} ({macro['breadth_bull_cnt']}/{macro['breadth_total']} sleeves IN)",
    )
    k3.metric(
        "Macro FCI Impulse (Risk)",
        f"{macro['fci_risk']:+.0f} / 100",
        f"10Y {macro['ust10y']:.2f}% · DXY {macro['dxy']:.2f}",
        delta_color="normal" if macro["fci_risk"] >= 0 else "inverse",
    )
    k4.metric(
        "Vol & De-Grossing (VIX / MOVE)",
        f"{macro['vix']:.2f} / {macro['move']:.0f}",
        f"VIX z={macro['vix_z']:+.2f}σ · MOVE z={macro['move_z']:+.2f}σ",
        delta_color="inverse" if macro["vix_z"] > 0 else "normal",
    )
    k5.metric(
        "BTC Live On-Chain MVRV",
        f"{macro['btc_mvrv']:.2f}×",
        f"Realized Px ${macro['btc_realized_px']:,.0f} (4Y {macro['btc_mvrv_z4y']:+.2f}σ)",
    )

    # Intra-week alert banner if any asset is crossing mid-week (Mon-Thu)
    alerts = [f"**{a['short']}**: {a['intraweek_alert']}" for a in live_assets if a["intraweek_alert"]]
    if alerts:
        st.info(" **Intra-Week Tape Preview (Unconfirmed until Friday 4pm ET Close):**  " + "  |  ".join(alerts))

    # Load latest Daily George Soros Post-Close Memo (auto-updated Weekdays 1:15 PM PT via GitHub Actions)
    memo_history = load_memo_history()
    latest_memo = st.session_state.get("live_soros_memo") or load_latest_memo()
    if latest_memo:
        verdict_txt = latest_memo.get("stance_verdict", "CIO BRIEFING")
        v_col = "#34d399" if "FORTRESS" in verdict_txt else ("#f59e0b" if "CAUTION" in verdict_txt or "WATCH" in verdict_txt else "#f87171")
        with st.expander(
            f"🎩 George Soros Daily Post-Close CIO Memo ({latest_memo.get('market_date', macro['as_of'])}) — "
            f"[{verdict_txt}] {latest_memo.get('headline', '')}",
            expanded=False,
        ):
            st.caption(
                f"Auto-published Weekdays at **1:15 PM PT (4:15 PM ET Post-Close)** · "
                f"Generated: `{latest_memo.get('generated_at_utc', 'N/A')}` · Brain: `{latest_memo.get('model_used', 'N/A')}` "
                f"(Full archive & on-demand refresh in **Tab 2: 🎩 Soros Daily Memo & Live News**)"
            )
            st.markdown(latest_memo.get("memo_markdown", latest_memo.get("memo_raw", "")))

    tabs = st.tabs([
        "🎯 Live Portfolio & 14-Asset Readouts",
        "🎩 Soros Daily Memo & Live News",
        "⚡ Triple-Lock Option Plays",
        "🔄 Soros Cycle Map & Asset Inspector",
        "🧠 Layer 2 Reflexivity & On-Chain Plumbing",
        "📈 64-Yr Walk-Forward Backtest Lab",
        "🛡️ First-Principles Red-Team Audit",
    ])

    # ==================== TAB 1: LIVE PORTFOLIO & 14-ASSET READOUTS ====================
    with tabs[0]:
        col_chart, col_ticket = st.columns([1.65, 1.35])

        with col_chart:
            st.markdown("#### Target Weight Today vs. Normal Full-Bull Base Sleeve")
            names_plot = ["3M T-Bills (SGOV)"] + [a["short"] for a in live_assets]
            target_plot = [cash_pct] + [a["target_wt_pct"] for a in live_assets]
            base_plot = [0.0] + [a["base_wt_pct"] for a in live_assets]

            fig_alloc = go.Figure()
            fig_alloc.add_trace(
                go.Bar(
                    y=names_plot[::-1],
                    x=base_plot[::-1],
                    name="Normal 1.0× Bull Base %",
                    orientation="h",
                    marker_color="rgba(148,163,184,0.28)",
                )
            )
            fig_alloc.add_trace(
                go.Bar(
                    y=names_plot[::-1],
                    x=target_plot[::-1],
                    name="Live Target Weight %",
                    orientation="h",
                    marker_color=["#38bdf8" if n == "3M T-Bills (SGOV)" else "#34d399" for n in names_plot[::-1]],
                    text=[f"{v:.2f}%" if v > 0 else "" for v in target_plot[::-1]],
                    textposition="outside",
                )
            )
            fig_alloc.update_layout(
                barmode="overlay",
                height=460,
                margin=dict(l=10, r=45, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=1.06, x=0),
                xaxis=dict(title="Portfolio Weight (%)", gridcolor="rgba(148,163,184,0.12)", ticksuffix="%"),
                yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_alloc, width="stretch")

        with col_ticket:
            st.markdown(f"#### Actionable Trade Ticket (${portfolio_usd:,.0f} Portfolio)")
            ticket_rows = [
                {
                    "Position": "Cash / 3M US T-Bills",
                    "Instrument": f"SGOV / BIL ({macro['tbill']:.2f}%)",
                    "Stage": "Capital Preserv.",
                    "L2 Dial": "Cash Sweep",
                    "Target %": f"{cash_pct:.2f}%",
                    "Target $": f"${portfolio_usd * cash_pct / 100:,.0f}",
                }
            ]
            for a in live_assets:
                if a["target_wt_pct"] > 0:
                    ticket_rows.append(
                        {
                            "Position": a["short"],
                            "Instrument": a["etf"],
                            "Stage": a["stage_short"],
                            "L2 Dial": f"{a['l2_mult']:.2f}× (L2 {a['l2_score']:+.0f})",
                            "Target %": f"{a['target_wt_pct']:.2f}%",
                            "Target $": f"${portfolio_usd * a['target_wt_pct'] / 100:,.0f}",
                        }
                    )
            # Also list top 4 closest Stage 1 watchlist candidates
            watch = sorted([a for a in live_assets if a["l1_gate"] == 0], key=lambda x: -x["pct_vs_40w"])[:4]
            st.dataframe(pd.DataFrame(ticket_rows), width="stretch", hide_index=True)

            st.markdown("##### 👀 Closest `Stage 1` Reclaim Watchlist (Friday Close Triggers)")
            watch_rows = [
                {
                    "Asset": w["short"],
                    "ETF": w["etf"],
                    "Live Px": w["fmt_price"],
                    "40W Trigger": w["fmt_ma40"],
                    "Dist to 40W": f"{w['pct_vs_40w']:+.2f}%",
                    "2Y Secular": "Bull (>104W)" if w["secular_2yr_uptrend"] else "Below 104W",
                    "Next Dial": f"{w['l2_mult']:.2f}×",
                }
                for w in watch
            ]
            st.dataframe(pd.DataFrame(watch_rows), width="stretch", hide_index=True)

        # Front-Page Triple-Lock Convexity & Option Setup Strip (V2 Anti-Hindsight Engine)
        top_opt_setups = [s for s in opt_scan.get("setups", []) if s["status_tier"] in ("actionable", "stalking", "coiled_knife")][:4]
        if top_opt_setups:
            st.markdown("#### ⚡ Front-Page Triple-Lock Option Setup Alerts (V2 Anti-Hindsight T-Bill Yield Sleeve)")
            st.caption(
                f"**Risk-Free T-Bill Interest Pool:** `${opt_scan['annual_tbill_yield_usd']:,.0f}/yr` (`${opt_scan['quarterly_tbill_yield_usd']:,.0f}/qtr`) · "
                f"**Per-Trade Risk Cap:** `${opt_scan['per_trade_risk_cap_usd']:,.0f}` (`0.50%`) · "
                f"**Active `3/3` Setups:** `{opt_scan['actionable_count']}` · **Coiled `2/3` Setups:** `{opt_scan['stalking_count']}` · "
                f"**100% ATM-Anchored 75-DTE Call Debit Spreads** *(Open **Tab 3: ⚡ Triple-Lock Option Plays** for 98-yr OOS proof & interactive payoff inspector)*"
            )
            fp_cols = st.columns(min(4, len(top_opt_setups)))
            for idx_o, s_opt in enumerate(top_opt_setups):
                sp = s_opt["spread"]
                tier_col = "#34d399" if s_opt["status_tier"] == "actionable" else ("#f59e0b" if s_opt["status_tier"] == "stalking" else "#fb923c")
                with fp_cols[idx_o]:
                    st.markdown(
                        f"""
                        <div class="asset-card" style="border-top:3px solid {tier_col}; height:100%;">
                            <div style="display:flex; justify-content:space-between; align-items:center; gap:4px; margin-bottom:0.2rem;">
                                <span style="font-weight:800; font-size:0.98rem; color:#f8fafc;">{s_opt['opt_tkr']} ({s_opt['short']})</span>
                                <span class="pill" style="background:{tier_col}22; color:{tier_col}; margin-right:0;">{s_opt['status_badge']}</span>
                            </div>
                            <div style="font-size:0.73rem; color:#a78bfa; font-weight:700; margin-bottom:0.25rem;">
                                {s_opt.get('playbook', 'Playbook A · Surviving Washout')}
                            </div>
                            <div style="font-size:0.78rem; color:#94a3b8; margin-bottom:0.3rem;">
                                Spot <b>${s_opt['spot']:.2f}</b> &nbsp;→&nbsp; 40W Baton <b>${s_opt['ma40_etf']:.2f}</b> ({s_opt['gap_to_40w_pct']:+.1f}%)
                            </div>
                            <div style="font-size:0.86rem; font-weight:700; color:#38bdf8; margin-bottom:0.25rem;">
                                {sp['ticket_str']}
                            </div>
                            <div style="font-size:0.8rem; color:#e2e8f0; margin-bottom:0.28rem;">
                                Est. Debit <b>${sp['debit']:.2f}</b> ({s_opt['contracts']}x = <b>${s_opt['total_risk_usd']:,.0f}</b>)
                                &nbsp;→&nbsp; <b style="color:#34d399;">${s_opt['total_max_value_usd']:,.0f} ({sp['payout_mult']:.2f}×)</b>
                            </div>
                            <div style="font-size:0.74rem; color:#fca5a5; margin-bottom:0.28rem;">
                                <b>2D Vol Stop:</b> &lt; <b>${s_opt.get('stop_price', 0):.2f}</b> (-{s_opt.get('stop_pct', 3.5):.1f}%)
                            </div>
                            <div style="font-size:0.74rem; color:#cbd5e1; line-height:1.35;">
                                <b>L1:</b> {s_opt['lock1_label']}<br>
                                <b>Next:</b> {s_opt['trigger_needed']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.markdown("#### Complete 14-Asset Two-Layer Diagnostic Matrix")
        matrix_df = pd.DataFrame(
            [
                {
                    "Asset": a["short"],
                    "Category": a["category"],
                    "ETF Proxy": a["etf"],
                    "Live Price": a["fmt_price"] + (f" ({a['aux_usdjpy']:.1f} ¥/$)" if a.get("aux_usdjpy") else ""),
                    "40W Anchor": a["fmt_ma40"],
                    "vs 40W %": a["pct_vs_40w"],
                    "vs 200W (4Y) %": a["pct_vs_200w"],
                    "Secular 4Y": "Bull (>200W)" if a["secular_4yr_uptrend"] else "Broken (<200W)",
                    "Soros Stage": a["stage_short"],
                    "40W Gate": "IN (1)" if a["l1_gate"] == 1 else "CASH (0)",
                    "L2 Score": a["l2_score"],
                    "L2 Dial": f"{a['l2_mult']:.2f}×",
                    "L3 News Sent": asset_news.get(a["key"], {}).get("sentiment", 0.0),
                    "L3 Divergence": asset_news.get(a["key"], {}).get("badge", "—"),
                    "Base %": a["base_wt_pct"],
                    "Target %": a["target_wt_pct"],
                    "Target $": round(portfolio_usd * a["target_wt_pct"] / 100.0, 0),
                }
                for a in live_assets
            ]
        )
        st.dataframe(
            matrix_df,
            width="stretch",
            hide_index=True,
            column_config={
                "vs 40W %": st.column_config.NumberColumn("vs 40W %", format="%+.2f%%"),
                "vs 200W (4Y) %": st.column_config.NumberColumn("vs 200W (4Y) %", format="%+.1f%%"),
                "L2 Score": st.column_config.NumberColumn("L2 Score", format="%+.1f"),
                "L3 News Sent": st.column_config.NumberColumn("L3 Sent", format="%+.2f"),
                "Base %": st.column_config.NumberColumn("Base %", format="%.2f%%"),
                "Target %": st.column_config.NumberColumn("Target %", format="%.2f%%"),
                "Target $": st.column_config.NumberColumn("Target $", format="$%,.0f"),
            },
        )

        st.markdown("#### Per-Asset Soros Reflexive Summaries (Where Each Asset Stands Today)")
        cat_filter = st.segmented_control(
            "Filter by Macro Pillar",
            options=["All 14 Assets", "Equities", "Commodities", "Rates & Credit", "Global & FX", "Crypto"],
            default="All 14 Assets",
        )
        filtered_cards = [
            a for a in live_assets if (cat_filter in (None, "All 14 Assets") or a["category"] == cat_filter)
        ]
        c_left, c_right = st.columns(2)
        for idx_card, a in enumerate(filtered_cards):
            target_col = c_left if idx_card % 2 == 0 else c_right
            gate_bg = "rgba(52,211,153,0.18)" if a["l1_gate"] > 0 else "rgba(148,163,184,0.15)"
            gate_fg = "#34d399" if a["l1_gate"] > 0 else "#cbd5e1"
            n_info = asset_news.get(a["key"], {})
            l3_badge = n_info.get("badge", "")
            l3_col = n_info.get("color", "#94a3b8")
            l3_hl = n_info.get("top_headline", "")
            hl_html = (
                f'<div style="font-size:0.78rem; color:#94a3b8; margin-top:0.38rem; border-top:1px solid rgba(148,163,184,0.12); padding-top:0.32rem;">'
                f'<b style="color:{l3_col};">{l3_badge}</b> (Sent {n_info.get("sentiment", 0):+.2f} · 5D {n_info.get("ret_5d", 0):+.1f}%): '
                f'<i>{l3_hl}</i></div>'
                if l3_badge
                else ""
            )
            with target_col:
                st.markdown(
                    f"""
                    <div class="asset-card" style="border-left: 4px solid {a['stage_color']};">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">
                            <div>
                                <span style="font-weight:700; font-size:1.02rem; color:#f8fafc;">{a['name']}</span>
                                <span style="color:#94a3b8; font-size:0.82rem;"> · {a['etf']}</span>
                            </div>
                            <div>
                                <span class="pill" style="background:{a['stage_color']}25; color:{a['stage_color']}; border:1px solid {a['stage_color']}55;">
                                    {a['stage_short']}
                                </span>
                                <span class="pill" style="background:{gate_bg}; color:{gate_fg};">
                                    Target: {a['target_wt_pct']:.2f}% (${portfolio_usd * a['target_wt_pct'] / 100:,.0f})
                                </span>
                            </div>
                        </div>
                        <div style="font-size:0.8rem; color:#94a3b8; margin-bottom:0.4rem;">
                            Price: <b style="color:#e2e8f0;">{a['fmt_price']}</b> &nbsp;|&nbsp;
                            40W MA: <b style="color:#e2e8f0;">{a['fmt_ma40']}</b> ({a['pct_vs_40w']:+.1f}%) &nbsp;|&nbsp;
                            2Y MA: {a['fmt_ma104']} ({a['pct_vs_104w']:+.1f}%) &nbsp;|&nbsp;
                            4Y MA: {a['fmt_ma200']} ({a['pct_vs_200w']:+.1f}%) &nbsp;|&nbsp;
                            L2: <b style="color:#38bdf8;">{a['l2_score']:+.1f}</b> ({a['reflexive_regime']})
                        </div>
                        <div style="font-size:0.88rem; color:#dbeafe; line-height:1.45;">
                            {a['summary']}
                        </div>
                        {hl_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ==================== TAB 2: SOROS DAILY MEMO & LAYER 3 LIVE NEWS ====================
    with tabs[1]:
        st.markdown("#### 🎩 Daily George Soros Post-Close CIO Memo (Weekdays 1:15 PM PT / 4:15 PM ET)")
        st.caption(
            "Automatically generated every weekday right after the US market close via **24/7 GitHub Actions + Gemini Search Grounding**, "
            "auditing all 14 sleeves, shadow-credit plumbing (`BIZD`, `WTI vs XLE`, `MSTR vs BTC`), live news wires, and yesterday's thesis."
        )

        m_col_sel, m_col_btn = st.columns([2.6, 1.0])
        # Merge session-refreshed memo into history list if present
        display_history = list(memo_history)
        if st.session_state.get("live_soros_memo"):
            live_m = st.session_state["live_soros_memo"]
            display_history = [live_m] + [h for h in display_history if h.get("market_date") != live_m.get("market_date")]

        with m_col_sel:
            if display_history:
                selected_memo_idx = st.selectbox(
                    "📚 60-Day Soros CIO Memo Journal",
                    options=list(range(len(display_history))),
                    format_func=lambda i: (
                        f"{display_history[i].get('market_date', 'N/A')} · "
                        f"[{display_history[i].get('stance_verdict', 'MEMO')}] "
                        f"{display_history[i].get('headline', '')[:72]}"
                    ),
                    index=0,
                    label_visibility="collapsed",
                )
                active_memo = display_history[selected_memo_idx]
            else:
                active_memo = None

        with m_col_btn:
            has_llm_key = bool(get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY") or get_secret("OPENAI_API_KEY"))
            btn_help = (
                "Calls Gemini API with Google Search grounding right now to write a fresh Soros memo on the live tape."
                if has_llm_key
                else "Add GEMINI_API_KEY in Streamlit Cloud Secrets (or GitHub Actions Secrets) to enable live LLM + Google Search synthesis."
            )
            if st.button("🎩 Refresh Soros Memo Now", width="stretch", help=btn_help):
                with st.spinner("George Soros is reading the 14-asset tape, shadow credit, option setups & live search..."):
                    fresh_m = generate_and_save_daily_soros_memo(
                        require_llm=False, preloaded_pipeline=data, preloaded_l3=l3, preloaded_options=opt_scan
                    )
                    st.session_state["live_soros_memo"] = fresh_m
                    st.rerun()

        if active_memo:
            v_txt = active_memo.get("stance_verdict", "CIO BRIEFING")
            v_bg = "#34d399" if "FORTRESS" in v_txt else ("#f59e0b" if "CAUTION" in v_txt or "WATCH" in v_txt else "#f87171")
            st.markdown(
                f"""
                <div class="soros-banner" style="border-left-color:{v_bg}; margin-top:0.35rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                        <div>
                            <span class="pill" style="background:{v_bg}25; color:{v_bg}; border:1px solid {v_bg}55;">{v_txt}</span>
                            <span style="font-size:0.8rem; color:#94a3b8;">
                                Market Close: <b>{active_memo.get('market_date', 'N/A')}</b> &nbsp;·&nbsp;
                                Published: <code>{active_memo.get('generated_at_utc', 'N/A')}</code> &nbsp;·&nbsp;
                                Engine: <code>{active_memo.get('model_used', 'N/A')}</code>
                            </span>
                        </div>
                    </div>
                    <div style="font-size:1.14rem; font-weight:700; color:#f8fafc; margin-top:0.45rem;">
                        “{active_memo.get('headline', '')}”
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                dod_list = active_memo.get("day_over_day_diffs", [])
                if dod_list:
                    st.caption("**🔄 Day-over-Day Regime Deltas:**  " + "  ·  ".join(dod_list[:3]))
                st.markdown(active_memo.get("memo_markdown", active_memo.get("memo_raw", "")))
                g_sources = active_memo.get("grounding_sources", [])
                if g_sources:
                    links_md = " · ".join(f"[{s.get('title', 'Source')[:40]}]({s['url']})" for s in g_sources if s.get("url"))
                    if links_md:
                        st.caption(f"**🌐 Grounded Web Sources Read by Soros:** {links_md}")

        st.divider()
        st.markdown("#### 📰 Layer 3 · Shadow-Credit Plumbing & News-vs.-Price Divergence")
        st.caption(
            "Powered by **StockData.org Entity-Sentiment API** + **Yahoo Finance Live Wire** (cached every 4h to preserve API quota; "
            "kept strictly separate from 64-year backtested Layer 1+2 weights to prevent short-history bias)."
        )

        plumb = l3.get("plumbing", {})
        sc_p = plumb.get("shadow_credit", {})
        od_p = plumb.get("oil_divergence", {})
        mw_p = plumb.get("mstr_wrapper", {})

        p_c1, p_c2, p_c3 = st.columns(3)
        p_c1.metric(
            "Shadow AI / Private Credit (BIZD vs IEF)",
            f"${sc_p.get('bizd_px', 0) or 0:.2f}",
            f"{sc_p.get('ratio_vs_50d_pct', 0):+.2f}% vs 50D · {sc_p.get('status', 'N/A')[:24]}",
            delta_color="inverse" if sc_p.get("stressed") else "normal",
        )
        p_c2.metric(
            "Physical Crude vs Energy (WTI vs XLE)",
            f"${od_p.get('wti_px', 0) or 0:.2f}/bbl",
            f"WTI 20D {od_p.get('wti_20d_pct', 0):+.1f}% vs XLE {od_p.get('xle_20d_pct', 0):+.1f}%",
            delta_color="inverse" if od_p.get("diverging") else "normal",
        )
        p_c3.metric(
            "BTC Corporate-Treasury Bid (MSTR vs BTC)",
            f"${mw_p.get('mstr_px', 0) or 0:.2f}",
            f"MSTR/BTC {mw_p.get('ratio_vs_50d_pct', 0):+.1f}% vs 50D · 5D {mw_p.get('mstr_5d_pct', 0):+.1f}%",
            delta_color="inverse" if mw_p.get("broken") else "normal",
        )

        with st.expander("📋 Quick Quantitative Layer 3 Bullet Summary", expanded=False):
            for b_line in l3.get("cio_briefing", []):
                st.markdown(f"- {b_line}")

        if asset_news:
            c_scat, c_tbl = st.columns([1.25, 1.35])
            with c_scat:
                st.markdown("##### News Sentiment vs. 5-Day Price Reaction Quadrant")
                fig_div = go.Figure()
                fig_div.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.4)")
                fig_div.add_vline(x=0, line_dash="dot", line_color="rgba(148,163,184,0.4)")
                xs = [asset_news[a["key"]]["sentiment"] for a in live_assets]
                ys = [asset_news[a["key"]]["ret_5d"] for a in live_assets]
                cols = [asset_news[a["key"]]["color"] for a in live_assets]
                txts = [a["short"] for a in live_assets]
                hovs = [
                    f"<b>{a['name']}</b><br>{asset_news[a['key']]['badge']}<br>"
                    f"News Sentiment: {asset_news[a['key']]['sentiment']:+.2f}<br>"
                    f"5D Return: {asset_news[a['key']]['ret_5d']:+.2f}% · 20D: {asset_news[a['key']]['ret_20d']:+.1f}%<br>"
                    f"Headline: {asset_news[a['key']]['top_headline'][:75]}"
                    for a in live_assets
                ]
                fig_div.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="markers+text", text=txts, textposition="top center",
                        marker=dict(size=13, color=cols, line=dict(width=1.5, color="#0b0f19")),
                        hovertext=hovs, hoverinfo="text", name="14 Assets",
                    )
                )
                fig_div.add_annotation(x=-0.35, y=max(ys + [3.0]) * 0.85, text="🟢 Bullish Surviving Test<br>(Bad News, Rising Price)", showarrow=False, font=dict(size=10, color="#34d399"))
                fig_div.add_annotation(x=0.35, y=min(ys + [-3.0]) * 0.85, text="🚨 Bearish News Failure<br>(Good News, Falling Price)", showarrow=False, font=dict(size=10, color="#f87171"))
                fig_div.update_layout(
                    height=390, margin=dict(l=10, r=10, t=15, b=15),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)",
                    xaxis=dict(title="Blended News Sentiment (-1 Panic to +1 Euphoria)", range=[-0.75, 0.75], gridcolor="rgba(148,163,184,0.12)"),
                    yaxis=dict(title="5-Day Price Reaction (%)", ticksuffix="%", gridcolor="rgba(148,163,184,0.12)"),
                    showlegend=False,
                )
                st.plotly_chart(fig_div, width="stretch")

            with c_tbl:
                st.markdown("##### Per-Asset Soros Divergence & Headline Readout")
                div_df = pd.DataFrame([
                    {
                        "Asset": a["short"],
                        "Stage": a["stage_short"],
                        "News Sent": asset_news[a["key"]]["sentiment"],
                        "5D Px %": asset_news[a["key"]]["ret_5d"],
                        "20D Px %": asset_news[a["key"]]["ret_20d"],
                        "Soros Divergence Signal": asset_news[a["key"]]["badge"],
                        "Latest Headline": asset_news[a["key"]]["top_headline"],
                    }
                    for a in live_assets
                ])
                st.dataframe(
                    div_df,
                    width="stretch",
                    hide_index=True,
                    height=390,
                    column_config={
                        "News Sent": st.column_config.NumberColumn(format="%+.2f"),
                        "5D Px %": st.column_config.NumberColumn(format="%+.2f%%"),
                        "20D Px %": st.column_config.NumberColumn(format="%+.1f%%"),
                    },
                )

            st.markdown("##### 📡 Live Multi-Asset News & Entity-Sentiment Wire (`StockData.org` + `Yahoo Finance`)")
            wire_cols = st.columns(2)
            for idx_w, item in enumerate(l3.get("headline_stream", [])[:14]):
                sc_v = item.get("sentiment", 0.0)
                sc_c = "#34d399" if sc_v > 0.1 else ("#f87171" if sc_v < -0.1 else "#94a3b8")
                link_html = f'<a href="{item["url"]}" target="_blank" style="color:#f8fafc; text-decoration:none; font-weight:600;">{item["title"]}</a>' if item.get("url") else f'<b>{item["title"]}</b>'
                with wire_cols[idx_w % 2]:
                    st.markdown(
                        f"""
                        <div class="asset-card" style="padding:0.7rem 0.9rem; margin-bottom:0.55rem;">
                            <div style="font-size:0.75rem; color:#94a3b8; margin-bottom:0.2rem;">
                                <span class="pill" style="background:{sc_c}22; color:{sc_c};">{item.get('symbols', '')} · {sc_v:+.2f}</span>
                                {item.get('source', '')} · {item.get('published', '')}
                            </div>
                            <div style="font-size:0.88rem; line-height:1.35;">{link_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # ==================== TAB 3: TRIPLE-LOCK OPTION PLAYS (V2 ANTI-HINDSIGHT ENGINE) ====================
    with tabs[2]:
        st.markdown("#### ⚡ Soros V2 Anti-Hindsight Triple-Lock Option Engine (100% ATM-Anchored Call Debit Spreads)")
        st.caption(
            "**Playbook A (Surviving Washout Bottoms, Below `40W` MA):** `≥ 1.5σ` washout + bad news stops pushing price down → `75-DTE` ATM Call Spread toward the `40W` Baton.  \n"
            "**Playbook B (Virgin Bull-Support Pullbacks, Rising `200D` MA):** Fast `≤ -2.0σ` flush onto a **Virgin `200-Day` SMA (`6M+` untouched)** or **Virgin Breakout Shelf** → `75-DTE` ATM Call Spread back to the swing high.  \n"
            "**Strict Risk Discipline:** 100% defined-risk spreads funded from 3M T-Bill interest + **2-Consecutive-Close `10D-Vol` Invalidation Stop** (salvages `~60%` DTE value if support breaks)."
        )

        bt = opt_scan.get("backtest_proof", {})
        if bt:
            with st.expander("🛡️ 98-Year Anti-Hindsight Red-Team Audit (1928–2026 + 26-Yr Blind Out-of-Sample + Real VIX)", expanded=False):
                st.markdown(
                    f"- **Dataset & Friction Rigor:** `{bt.get('period')}` · `{bt.get('execution_rigor')}`\n"
                    f"- **Walk-Forward Out-of-Sample Proof:** Pre-2000 Discovery (`1928–1999`): **`+{bt.get('pre2000_ev_pct')}%` EV/trade** · "
                    f"**26-Year Blind Out-of-Sample (`2000–2026`): `+{bt.get('oos_2000_2026_ev_pct')}%` EV/trade** (`+{bt.get('close_t0_ev_pct')}%` T+0 close EV)\n"
                    f"- **De-Clustered Macro Significance:** **`+{bt.get('declustered_ev_pct')}%` EV** across **`{bt.get('independent_clusters')}` independent macro events (`t = {bt.get('declustered_t_stat')}`, `p < 0.002`)**\n"
                    f"- **Zero-BS Universe Filter:** {bt.get('excluded_note')}"
                )

        oc1, oc2, oc3, oc4 = st.columns(4)
        oc1.metric(
            "Annual Free T-Bill Yield Pool",
            f"${opt_scan['annual_tbill_yield_usd']:,.0f} / yr",
            f"${opt_scan['quarterly_tbill_yield_usd']:,.0f} / qtr @ {macro['tbill']:.2f}%",
        )
        oc2.metric(
            "Target Risk Budget Per Trade",
            f"${opt_scan['per_trade_risk_cap_usd']:,.0f}",
            f"{(opt_scan['per_trade_risk_cap_usd'] / portfolio_usd) * 100:.2f}% of ${portfolio_usd:,.0f} (~6 wks T-Bill yield)",
        )
        oc3.metric(
            "🟢 3/3 Actionable Spreads",
            f"{opt_scan['actionable_count']}",
            "All 3 locks open (execute T+1)",
        )
        oc4.metric(
            "🟡/🟠 2/3 Coiled Spreads",
            f"{opt_scan['stalking_count']}",
            "Stretched — awaiting Lock 2 floor test",
        )

        all_setups = opt_scan.get("setups", [])
        if all_setups:
            st.divider()
            st.markdown("##### 🏃 Interactive Relay-Race Payoff, ATM Spread & `2D-Vol` Stop Inspector")
            sel_opt_idx = st.selectbox(
                "Select Validated Growth / Commodity / Crypto ETF Setup to Inspect (10 Eligible Sleeves)",
                options=list(range(len(all_setups))),
                format_func=lambda i: (
                    f"{all_setups[i]['opt_tkr']} ({all_setups[i]['short']}) — "
                    f"{all_setups[i]['status_badge']} · {all_setups[i].get('playbook', 'Playbook A')} · "
                    f"{all_setups[i]['spread']['ticket_str']} [{all_setups[i]['spread']['payout_mult']:.2f}× Max]"
                ),
                index=0,
            )
            s_sel = all_setups[sel_opt_idx]
            sp_sel = s_sel["spread"]

            col_payoff, col_card = st.columns([1.45, 1.15])
            with col_payoff:
                spot_v = s_sel["spot"]
                ma40_v = s_sel["ma40_etf"]
                stop_v = s_sel.get("stop_price", round(spot_v * 0.965, 2))
                k_l = sp_sel["k_long"]
                k_s = sp_sel["k_short"]
                deb_v = sp_sel["debit"]
                cnt_v = s_sel["contracts"]

                p_min = min(spot_v, ma40_v, stop_v, k_l, k_s) * 0.88
                p_max = max(spot_v, ma40_v, k_l, k_s) * 1.16
                px_grid = np.linspace(p_min, p_max, 160)

                opt_pnl_curve = (np.maximum(0.0, px_grid - k_l) - np.maximum(0.0, px_grid - k_s) - deb_v) * 100.0 * cnt_v
                # Core ETF sleeve takes/holds the baton above the 40W MA (~7.5% base sleeve weight)
                core_notional = portfolio_usd * 0.075
                core_shares = core_notional / max(1.0, ma40_v)
                core_pnl_curve = np.where(px_grid >= ma40_v, (px_grid - ma40_v) * core_shares, 0.0)
                comb_curve = opt_pnl_curve + core_pnl_curve

                fig_opt = go.Figure()
                fig_opt.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.45)")
                fig_opt.add_vline(
                    x=stop_v, line_dash="dot", line_color="#f87171",
                    annotation_text=f"2D Stop ${stop_v:.2f}", annotation_position="bottom left",
                )
                fig_opt.add_vline(
                    x=spot_v, line_dash="dot", line_color="#94a3b8",
                    annotation_text=f"Spot ${spot_v:.2f}", annotation_position="top left",
                )
                fig_opt.add_vline(
                    x=ma40_v, line_dash="dash", line_color="#f59e0b",
                    annotation_text=f"40W Baton ${ma40_v:.2f}", annotation_position="top right",
                )
                fig_opt.add_trace(
                    go.Scatter(
                        x=px_grid, y=opt_pnl_curve, mode="lines",
                        name=f"Runner 1 · {s_sel['opt_tkr']} ATM Spread @ Exp ($)",
                        line=dict(color="#38bdf8", width=2.4, dash="dash"),
                    )
                )
                fig_opt.add_trace(
                    go.Scatter(
                        x=px_grid, y=comb_curve, mode="lines",
                        name="Combined Relay (Spread + Core ETF > 40W)",
                        line=dict(color="#34d399", width=3.0),
                    )
                )
                fig_opt.update_layout(
                    height=370,
                    margin=dict(l=15, r=15, t=30, b=15),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(19,27,46,0.42)",
                    xaxis=dict(title=f"{s_sel['opt_tkr']} ETF Price at Expiration ($)", tickprefix="$", gridcolor="rgba(148,163,184,0.12)"),
                    yaxis=dict(title="Net P&L ($ USD)", tickprefix="$", gridcolor="rgba(148,163,184,0.12)"),
                    legend=dict(orientation="h", y=1.12, x=0),
                )
                st.plotly_chart(fig_opt, width="stretch")

            with col_card:
                st.markdown(
                    f"""
                    <div class="soros-banner" style="margin-bottom:0.5rem;">
                        <div style="font-size:0.78rem; color:#a78bfa; text-transform:uppercase; font-weight:700;">
                            {s_sel.get('playbook', 'Playbook A')} · {s_sel['opt_label']} ({s_sel['stage_short']})
                        </div>
                        <div style="font-size:1.08rem; font-weight:800; color:#f8fafc; margin:0.25rem 0;">
                            {sp_sel['ticket_str']}
                        </div>
                        <div style="font-size:0.85rem; color:#cbd5e1; line-height:1.52;">
                            • <b>Suggested Size:</b> <b>{s_sel['contracts']} spread(s)</b> @ Est. Net Debit <b>${sp_sel['debit']:.2f}/sh</b> (Est. IV {sp_sel['iv_pct']:.0f}%)<br>
                            • <b>Max Expiry Risk (Capped):</b> <b style="color:#f87171;">-${s_sel['total_risk_usd']:,.0f}</b> ({s_sel['total_risk_pct']:.2f}% of portfolio)<br>
                            • <b>2-Day Vol Invalidation Stop:</b> <b style="color:#fca5a5;">&lt; ${s_sel.get('stop_price', 0):.2f} (-{s_sel.get('stop_pct', 3.5):.1f}%)</b> <i>(salvages ~60% DTE value)</i><br>
                            • <b>Max Spread Value:</b> <b style="color:#34d399;">${s_sel['total_max_value_usd']:,.0f}</b> (<b>+${s_sel['total_net_profit_usd']:,.0f}</b> net profit · <b>{sp_sel['payout_mult']:.2f}×</b> return)<br>
                            • <b>Breakeven @ Exp:</b> <b>${sp_sel['breakeven']:.2f}</b> &nbsp;|&nbsp; <b>Note:</b> {sp_sel['baton_note']}<br>
                            <hr style="border-color:rgba(148,163,184,0.2); margin:0.45rem 0;">
                            <b>Lock 1 (Sigma):</b> {s_sel['lock1_label']}<br>
                            <b>Lock 2 (Support / News):</b> {s_sel['lock2_label']}<br>
                            <b>Lock 3 (ATM Spread):</b> {s_sel['lock3_label']}<br>
                            <b>Action / Trigger:</b> {s_sel['trigger_needed']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("##### 📋 Complete Ranked V2 Triple-Lock Option Scanner (10 Validated Sleeves)")
            opt_df = pd.DataFrame([
                {
                    "Status": s["status_badge"],
                    "Playbook": s.get("playbook", "Playbook A"),
                    "Option ETF": s["opt_tkr"],
                    "Macro Sleeve": s["short"],
                    "Spot $": s["spot"],
                    "40W Baton $": s["ma40_etf"],
                    "2D Stop $": s.get("stop_price", 0.0),
                    "75-DTE ATM Spread Ticket": s["spread"]["ticket_str"],
                    "Est Debit": s["spread"]["debit"],
                    "Qty": s["contracts"],
                    "Max Risk $": s["total_risk_usd"],
                    "Max Value $": s["total_max_value_usd"],
                    "Payout": f"{s['spread']['payout_mult']:.2f}×",
                    "Lock 1 (Sigma)": s["lock1_label"],
                    "Lock 2 (Floor / Virgin Support)": s["lock2_label"],
                    "Exact Trigger / Action": s["trigger_needed"],
                }
                for s in all_setups
            ])
            st.dataframe(
                opt_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Spot $": st.column_config.NumberColumn(format="$%.2f"),
                    "40W Baton $": st.column_config.NumberColumn(format="$%.2f"),
                    "2D Stop $": st.column_config.NumberColumn(format="$%.2f"),
                    "Est Debit": st.column_config.NumberColumn(format="$%.2f"),
                    "Max Risk $": st.column_config.NumberColumn(format="$%,.0f"),
                    "Max Value $": st.column_config.NumberColumn(format="$%,.0f"),
                },
            )

    # ==================== TAB 4: SOROS CYCLE MAP & ASSET INSPECTOR ====================
    with tabs[3]:
        st.markdown("#### Live 14-Asset Placement on the Sorosian Boom-Bust Reflexivity Curve")
        # Smooth archetypal Soros curve
        curve_x = [2, 11, 23, 31, 35, 41, 48, 56, 61, 67, 73, 79, 85, 91, 97]
        curve_y = [15, 24, 43, 52, 40, 56, 72, 88, 96, 86, 76, 56, 40, 22, 12]
        eq_y = [14, 18, 25, 31, 34, 39, 46, 53, 57, 55, 50, 42, 33, 22, 15]

        fig_cycle = go.Figure()
        fig_cycle.add_trace(
            go.Scatter(
                x=curve_x,
                y=eq_y,
                mode="lines",
                line=dict(color="rgba(148,163,184,0.45)", width=2, dash="dash"),
                name="40W Equilibrium Anchor (Manipulative Reality)",
            )
        )
        fig_cycle.add_trace(
            go.Scatter(
                x=curve_x,
                y=curve_y,
                mode="lines",
                line=dict(color="#38bdf8", width=3.5, shape="spline"),
                name="Market Price Perception (Reflexive Boom-Bust)",
            )
        )
        # Stage labels
        st_x_pos = {1: 11, 2: 23, 3: 35, 4: 48, 5: 61, 6: 73, 7: 85, 8: 94}
        st_y_pos = {1: 24, 2: 43, 3: 40, 4: 72, 5: 96, 6: 76, 7: 40, 8: 16}
        for s_num, sm in STAGE_META.items():
            fig_cycle.add_annotation(
                x=st_x_pos[s_num],
                y=st_y_pos[s_num] + (7 if s_num != 3 else -8),
                text=f"<b>{sm['short']}</b>",
                showarrow=False,
                font=dict(size=11, color=sm["color"]),
            )

        # Plot live 14 assets with deterministic jitter within shared stages so zero labels overlap!
        by_stage = {}
        for a in live_assets:
            by_stage.setdefault(a["stage"], []).append(a)

        px_x, px_y, px_txt, px_col, px_hover = [], [], [], [], []
        for s_num, group in by_stage.items():
            group_sorted = sorted(group, key=lambda item: -item["pct_vs_40w"])
            n_g = len(group_sorted)
            for j, a in enumerate(group_sorted):
                offset_x = (j - (n_g - 1) / 2.0) * 2.1 if n_g > 1 else 0.0
                offset_y = ((j % 3) - 1) * 4.5 if n_g > 2 else 0.0
                px_x.append(st_x_pos[s_num] + offset_x)
                px_y.append(st_y_pos[s_num] + offset_y)
                px_txt.append(a["short"])
                px_col.append(a["stage_color"])
                px_hover.append(
                    f"<b>{a['name']}</b><br>Stage: {a['stage_name']}<br>"
                    f"Price: {a['fmt_price']} ({a['pct_vs_40w']:+.1f}% vs 40W)<br>"
                    f"L2 Score: {a['l2_score']:+.1f} ({a['l2_mult']:.2f}×)<br>"
                    f"Target Weight: {a['target_wt_pct']:.2f}%"
                )

        fig_cycle.add_trace(
            go.Scatter(
                x=px_x,
                y=px_y,
                mode="markers+text",
                text=px_txt,
                textposition="top center",
                marker=dict(size=14, color=px_col, line=dict(width=2, color="#0b0f19")),
                hovertext=px_hover,
                hoverinfo="text",
                name="Live 14 Assets",
            )
        )
        fig_cycle.update_layout(
            height=410,
            margin=dict(l=15, r=15, t=15, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,27,46,0.45)",
            xaxis=dict(visible=False, range=[0, 102]),
            yaxis=dict(visible=False, range=[0, 112]),
            legend=dict(orientation="h", y=1.06, x=0),
        )
        st.plotly_chart(fig_cycle, width="stretch")

        st.divider()
        st.markdown("#### Deep-Dive Asset Cycle & Layer 2 Conviction Inspector")
        c_sel1, c_sel2, c_sel3 = st.columns([1.8, 1.2, 1.0])
        asset_keys_ordered = [a["key"] for a in live_assets]
        asset_labels = {a["key"]: f"{a['name']} ({a['short']} · {a['stage_short']})" for a in live_assets}
        with c_sel1:
            insp_key = st.selectbox("Select Asset to Inspect", options=asset_keys_ordered, format_func=lambda k: asset_labels[k], index=0)
        with c_sel2:
            lookback_choice = st.selectbox("Chart Horizon", ["3 Years", "5 Years", "10 Years", "20 Years", "Max Full History"], index=2)
        with c_sel3:
            log_scale = st.toggle("Log Price Scale", value=True)

        f_insp = data["frames"][insp_key].dropna(subset=["px_close", "px_ma_slow"]).copy()
        lb_map = {"3 Years": 156, "5 Years": 261, "10 Years": 522, "20 Years": 1044, "Max Full History": len(f_insp)}
        f_sub = f_insp.tail(lb_map[lookback_choice])
        a_meta = next(a for a in live_assets if a["key"] == insp_key)

        fig_insp = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.68, 0.32],
            subplot_titles=(
                f"{a_meta['name']} — Weekly Price vs. 10W, 40W & 104W (2Y) Anchors",
                "Layer 2 Soros Reflexive Conviction Score (-100 Hostile to +100 Press)",
            ),
        )
        fig_insp.add_trace(
            go.Scatter(x=f_sub.index, y=f_sub["px_close"], name="Weekly Price", line=dict(color="#f8fafc", width=2.2)),
            row=1, col=1,
        )
        fig_insp.add_trace(
            go.Scatter(x=f_sub.index, y=f_sub["px_ma_fast"], name="10W Fast Feedback MA", line=dict(color="#38bdf8", width=1.3, dash="dot")),
            row=1, col=1,
        )
        fig_insp.add_trace(
            go.Scatter(x=f_sub.index, y=f_sub["px_ma_slow"], name="40W Equilibrium Anchor", line=dict(color="#f59e0b", width=2.0)),
            row=1, col=1,
        )
        fig_insp.add_trace(
            go.Scatter(x=f_sub.index, y=f_sub["px_ma_104w"], name="104W (2Y) Cycle MA", line=dict(color="#a78bfa", width=1.6, dash="dash")),
            row=1, col=1,
        )
        if "px_ma_200w" in f_sub.columns:
            fig_insp.add_trace(
                go.Scatter(x=f_sub.index, y=f_sub["px_ma_200w"], name="200W (4Y) Secular MA", line=dict(color="#34d399", width=1.8, dash="longdash")),
                row=1, col=1,
            )

        l2_colors = ["#34d399" if v >= 15 else ("#f87171" if v <= -15 else "#94a3b8") for v in f_sub["l2_score"]]
        fig_insp.add_trace(
            go.Bar(x=f_sub.index, y=f_sub["l2_score"], name="Layer 2 Score", marker_color=l2_colors),
            row=2, col=1,
        )
        fig_insp.add_hline(y=20, line_dash="dot", line_color="#34d399", row=2, col=1)
        fig_insp.add_hline(y=-20, line_dash="dot", line_color="#f87171", row=2, col=1)

        fig_insp.update_yaxes(type="log" if log_scale else "linear", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_insp.update_yaxes(range=[-100, 100], gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_insp.update_layout(
            height=560,
            margin=dict(l=15, r=15, t=40, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(19,27,46,0.38)",
            legend=dict(orientation="h", y=1.08, x=0),
        )
        st.plotly_chart(fig_insp, width="stretch")
        st.info(f"**Live {a_meta['short']} Summary:** {a_meta['summary']}")

    # ==================== TAB 5: LAYER 2 REFLEXIVITY & ON-CHAIN PLUMBING ====================
    with tabs[4]:
        st.markdown("#### Real-Time Layer 2 Macro Plumbing & Bitcoin On-Chain Cost-Basis Engine")
        m_sub = data["macro_df"].dropna(subset=["ust10y"]).tail(522)  # Trailing 10 years weekly

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            fig_fci = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                subplot_titles=("US 10Y Treasury Yield vs 26W MA (%)", "US Dollar Index (DXY) vs 26W MA"),
            )
            fig_fci.add_trace(go.Scatter(x=m_sub.index, y=m_sub["ust10y"], name="10Y Yield", line=dict(color="#f87171", width=2)), row=1, col=1)
            fig_fci.add_trace(go.Scatter(x=m_sub.index, y=m_sub["ust10y_ma26"], name="10Y 26W MA", line=dict(color="#94a3b8", dash="dash")), row=1, col=1)
            fig_fci.add_trace(go.Scatter(x=m_sub.index, y=m_sub["dxy"], name="DXY", line=dict(color="#38bdf8", width=2)), row=2, col=1)
            fig_fci.add_trace(go.Scatter(x=m_sub.index, y=m_sub["dxy_ma26"], name="DXY 26W MA", line=dict(color="#94a3b8", dash="dash")), row=2, col=1)
            fig_fci.update_layout(height=420, margin=dict(l=10, r=10, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", showlegend=False)
            st.plotly_chart(fig_fci, width="stretch")

        with c_m2:
            fig_vol = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                subplot_titles=("HY Credit / 10Y Treasury Spread Ratio (Rising = Bullish Credit)", "VIX & MOVE Causal 52W Z-Scores (Spikes = VaR De-Grossing)"),
            )
            fig_vol.add_trace(go.Scatter(x=m_sub.index, y=m_sub["credit_ratio"], name="HY/UST Ratio", line=dict(color="#34d399", width=2)), row=1, col=1)
            fig_vol.add_trace(go.Scatter(x=m_sub.index, y=m_sub["credit_ratio_ma26"], name="26W MA", line=dict(color="#94a3b8", dash="dash")), row=1, col=1)
            fig_vol.add_trace(go.Scatter(x=m_sub.index, y=m_sub["vix_z"], name="VIX 52W Z", line=dict(color="#f59e0b", width=1.8)), row=2, col=1)
            fig_vol.add_trace(go.Scatter(x=m_sub.index, y=m_sub["move_z"], name="MOVE 52W Z", line=dict(color="#a78bfa", width=1.6)), row=2, col=1)
            fig_vol.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.4)", row=2, col=1)
            fig_vol.update_layout(height=420, margin=dict(l=10, r=10, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", legend=dict(orientation="h", y=1.08, x=0))
            st.plotly_chart(fig_vol, width="stretch")

        st.markdown("#### Bitcoin Reflexive Cost-Basis Stress Tester (Spot vs. CoinMetrics Realized Price & Live MVRV)")
        btc_wk = data["frames"]["BTC"].dropna(subset=["px_close", "btc_mvrv"]).tail(620)
        fig_btc = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.62, 0.38],
            subplot_titles=("BTC Spot Price vs. Network Realized Price (Log Scale)", "Live CoinMetrics MVRV Ratio & 1.0× Deep-Value Floor"),
        )
        fig_btc.add_trace(go.Scatter(x=btc_wk.index, y=btc_wk["px_close"], name="BTC Spot ($)", line=dict(color="#f59e0b", width=2.2)), row=1, col=1)
        fig_btc.add_trace(go.Scatter(x=btc_wk.index, y=btc_wk["btc_realized_px"], name="Network Realized Price ($)", line=dict(color="#34d399", width=2.2, dash="dash")), row=1, col=1)
        fig_btc.add_trace(go.Scatter(x=btc_wk.index, y=btc_wk["px_ma_slow"], name="40W Equilibrium MA", line=dict(color="#38bdf8", width=1.5)), row=1, col=1)
        fig_btc.add_trace(go.Scatter(x=btc_wk.index, y=btc_wk["btc_mvrv"], name="MVRV Ratio", line=dict(color="#e2e8f0", width=1.9)), row=2, col=1)
        fig_btc.add_hline(y=1.0, line_dash="dash", line_color="#34d399", annotation_text="1.0× Realized Cost Basis Floor", row=2, col=1)
        fig_btc.update_yaxes(type="log", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_btc.update_yaxes(gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_btc.update_layout(height=490, margin=dict(l=15, r=15, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig_btc, width="stretch")

        st.markdown("#### First-Principles Asset-Class Manipulative Function Polarity ($x = \\phi(y)$)")
        st.dataframe(
            pd.DataFrame([
                {"Macro Regime": "Equities, Credit & BTC", "Sleeves": "SP500, NASDAQ, SEMIS, RUT, NIKKEI, HSI, HYG, BTC", "Manipulative Tailwinds (+P1)": "Tightening Credit Spreads + Falling 10Y Yields + Weakening DXY", "Vol Polarity (+P2)": "Calm/Falling VIX & Own-Vol"},
                {"Macro Regime": "Cyclical Real Commodities", "Sleeves": "ENERGY (XLE), COPPER", "Manipulative Tailwinds (+P1)": "Expanding Credit/Demand + Weakening DXY (NOT penalized for rising 10Y yields during inflation booms!)", "Vol Polarity (+P2)": "Calm VIX & Contained Commodity Vol"},
                {"Macro Regime": "Monetary Hard Reserve", "Sleeves": "GOLD", "Manipulative Tailwinds (+P1)": "Falling Yields/Real Rates + Dollar Debasement (Weak DXY) + Sovereign Bond Vol (MOVE)", "Vol Polarity (+P2)": "Own-Vol Only (Immune to Equity VIX Panic)"},
                {"Macro Regime": "Safe-Haven Duration", "Sleeves": "TLT (20+Y), UST10Y (IEF)", "Manipulative Tailwinds (+P1)": "Falling 10Y Yields + Widening Credit Spreads (Recession Flight-to-Safety)", "Vol Polarity (+P2)": "Calm Bond Volatility (MOVE) & Own-Vol"},
                {"Macro Regime": "Carry-Unwind Safe Haven FX", "Sleeves": "JPY_USD (FXY Long Yen)", "Manipulative Tailwinds (+P1)": "Falling US Yields + Spiking Equity VIX (Forced Global Carry Unwind!) + Weak DXY", "Vol Polarity (+P2)": "Own-Vol Only"},
            ]),
            width="stretch",
            hide_index=True,
        )

    # ==================== TAB 6: 64-YR WALK-FORWARD BACKTEST LAB ====================
    with tabs[5]:
        st.markdown("#### Multi-Decade Walk-Forward Portfolio Backtest (Monday Execution + Friction + T-Bill Cash Sweep)")
        h_choice = st.radio(
            "Select Test Window",
            options=[
                ("modern_2011_now", "Modern All-14 Era incl. BTC & Live On-Chain (2011–Present)"),
                ("oos_2000_now", "Strict Out-of-Sample Walk-Forward (2000–Present, 27 Yrs)"),
                ("pre_1962_1999", "Pre-2000 Calibration Era (1962–1999, 37 Yrs)"),
                ("full_1962_now", "Full 64-Year Multi-Cycle History (1962–Present)"),
            ],
            format_func=lambda x: x[1],
            horizontal=True,
        )
        wkey = h_choice[0]
        d0_map = {"modern_2011_now": "2011-05-01", "oos_2000_now": "2000-01-01", "pre_1962_1999": "1962-10-05", "full_1962_now": "1962-10-05"}
        d0 = d0_map[wkey]
        d1 = "1999-12-31" if wkey == "pre_1962_1999" else "2099-12-31"

        pr = data["portfolio_returns"]
        s_bh = pr["mn_bh"][(pr["mn_bh"].index >= d0) & (pr["mn_bh"].index <= d1)]
        s_l1 = pr["l1_mn"][(pr["l1_mn"].index >= d0) & (pr["l1_mn"].index <= d1)]
        s_l2_mn = pr["l2_mn"][(pr["l2_mn"].index >= d0) & (pr["l2_mn"].index <= d1)]
        s_l2_sg = pr["l2_sg"][(pr["l2_sg"].index >= d0) & (pr["l2_sg"].index <= d1)]

        def eq_and_dd(rs: pd.Series):
            eq = np.exp(np.log1p(rs.clip(lower=-0.99)).cumsum()) * 100.0
            dd = (eq / eq.cummax() - 1.0) * 100.0
            return eq, dd

        eq_bh, dd_bh = eq_and_dd(s_bh)
        eq_l1, dd_l1 = eq_and_dd(s_l1)
        eq_l2m, dd_l2m = eq_and_dd(s_l2_mn)
        eq_l2s, dd_l2s = eq_and_dd(s_l2_sg)

        fig_bt = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.64, 0.36],
            subplot_titles=("Cumulative Growth of $100 (Log Scale, Net of Friction)", "Underwater Drawdown (%) — Cutting Crash Pain >50%"),
        )
        fig_bt.add_trace(go.Scatter(x=eq_bh.index, y=eq_bh, name="Macro-Neutral Buy & Hold", line=dict(color="#94a3b8", width=1.8, dash="dot")), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq_l1.index, y=eq_l1, name="Layer-1 Price Gate Only (Macro-Neutral)", line=dict(color="#38bdf8", width=2.0)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq_l2m.index, y=eq_l2m, name="Soros L1+L2 Reflexive (Macro-Neutral Zero-Hindsight)", line=dict(color="#34d399", width=2.6)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq_l2s.index, y=eq_l2s, name="Soros L1+L2 Reflexive (Growth-Tilted Sleeves)", line=dict(color="#f59e0b", width=2.1)), row=1, col=1)

        fig_bt.add_trace(go.Scatter(x=dd_bh.index, y=dd_bh, name="B&H Drawdown", line=dict(color="#f87171", width=1.4), fill="tozeroy", fillcolor="rgba(248,113,113,0.12)"), row=2, col=1)
        fig_bt.add_trace(go.Scatter(x=dd_l2m.index, y=dd_l2m, name="Soros L1+L2 Drawdown", line=dict(color="#34d399", width=1.8)), row=2, col=1)

        fig_bt.update_yaxes(type="log", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_bt.update_yaxes(ticksuffix="%", gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_bt.update_layout(height=540, margin=dict(l=15, r=15, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig_bt, width="stretch")

        perf_w = data["alloc_perf"][wkey]
        model_names = [
            ("ew_bh", "1. Equal-Weight 1/N Buy & Hold (Zero Params)"),
            ("mn_bh", "2. Macro-Neutral Buy & Hold (Zero Winner Bias)"),
            ("l1_ew", "3. Layer-1 Gate Only + Equal-Weight 1/N"),
            ("l1_mn", "4. Layer-1 Gate Only + Macro-Neutral"),
            ("l2_ew", "5. Full Soros L1+L2 + Equal-Weight 1/N (Zero Handpicked Weights)"),
            ("l2_mn", "6. Full Soros L1+L2 + Macro-Neutral (Recommended Default)"),
            ("l2_sg", "7. Full Soros L1+L2 + Growth-Tilted Sleeves"),
        ]
        bt_rows = []
        for mk, mlbl in model_names:
            st_m = perf_w[mk]
            bt_rows.append({
                "Portfolio Model": mlbl,
                "Years": st_m["years"],
                "CAGR %": st_m["cagr_pct"],
                "Ann. Vol %": st_m["vol_pct"],
                "Max Drawdown %": st_m["max_dd_pct"],
                "Sharpe": st_m["sharpe"],
                "Sortino": st_m["sortino"],
                "Calmar (CAGR/|DD|)": st_m["calmar"],
                "Avg Invested %": st_m["avg_invested_pct"],
            })
        st.dataframe(
            pd.DataFrame(bt_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "CAGR %": st.column_config.NumberColumn(format="%.2f%%"),
                "Ann. Vol %": st.column_config.NumberColumn(format="%.2f%%"),
                "Max Drawdown %": st.column_config.NumberColumn(format="%.2f%%"),
                "Avg Invested %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        st.markdown("#### Individual Asset Multi-Decade Layer-1 Cycle Spine vs. Buy & Hold")
        indiv_rows = []
        for a in live_assets:
            fk = data["frames"][a["key"]].dropna(subset=["fwd_ret", "stage"]).copy()
            r_b = fk["fwd_ret"]
            g_s = fk["l1_gate"]
            tc_k = 0.0030 if a["key"] in ("BTC", "COPPER", "ENERGY") else 0.0015
            rf_k = data["portfolio_returns"]["cash"].reindex(fk.index).ffill().fillna(0.0)
            r_c = g_s * r_b + (1.0 - g_s) * rf_k - g_s.diff().abs().fillna(g_s) * tc_k
            m_b = calc_perf_metrics(r_b, rf_k)
            m_c = calc_perf_metrics(r_c, rf_k)
            if m_b and m_c:
                indiv_rows.append({
                    "Asset": a["name"],
                    "History (Yrs)": m_b["years"],
                    "B&H CAGR %": m_b["cagr_pct"],
                    "Cycle CAGR %": m_c["cagr_pct"],
                    "B&H MaxDD %": m_b["max_dd_pct"],
                    "Cycle MaxDD %": m_c["max_dd_pct"],
                    "B&H Sharpe": m_b["sharpe"],
                    "Cycle Sharpe": m_c["sharpe"],
                    "B&H Calmar": m_b["calmar"],
                    "Cycle Calmar": m_c["calmar"],
                })
        st.dataframe(pd.DataFrame(indiv_rows), width="stretch", hide_index=True)

    # ==================== TAB 7: FIRST-PRINCIPLES RED-TEAM AUDIT ====================
    with tabs[6]:
        st.markdown("#### 🛡️ First-Principles Anti-Hindsight & Reflexivity Red-Team Audit")
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            st.markdown(
                """
                ##### 1. Eliminating Hindsight & Lookahead Traps
                - **Strict Friday → Monday Execution Lag**: Signals are evaluated exclusively on Friday weekly closes (`W-FRI`) and executed at the *following* week's opening/Monday bar (`exec_tr.shift(-1)` → `shift(-2)`), deducting `15–30 bps` turnover friction on every weight change.
                - **Zero Winner-Selection Hindsight**: Our default **Macro-Neutral** base budget assigns the exact same `6.67%` base sleeve to all 6 global equity indices (`S&P 500`, `Nasdaq`, `Semis`, `Russell 2000`, `Nikkei 225`, `China Hang Seng`), `8.0%` to each commodity, `7.0%` to each bond/credit/FX sleeve, and `8.0%` to `BTC`—so 2026 winners (`SMH`, `QQQ`) receive zero ex-post favoritism over Japan or China. Even on pure `1/N` Equal-Weight (`Model 5`), Layer 2 increases OOS Sharpe, Sortino, Calmar, and CAGR.
                - **Zero Fixed-Level Regime Thresholds**: Static cutoffs like `VIX > 24` or `MVRV > 2.85` fail across decades as market structure evolves. Every Layer 2 feed uses **strictly causal rolling z-scores** (`52W` for macro plumbing; `208W` / 4-year cycle window for `log(MVRV)` to adapt automatically to Bitcoin's diminishing cycle peaks).
                - **Intra-Week Whipsaw Guard**: Mid-week live updates (`Mon–Thu`) update prices and trigger distances in real time, but official portfolio gates only flip on confirmed Friday closes.
                """
            )
        with c_r2:
            st.markdown(
                """
                ##### 2. True Two-Way Sorosian Reflexivity ($y = f(x) \\leftrightarrow x = \\phi(y)$)
                - **Gate vs. Dial Separation**: Layer 1 (`40W` & `10W` MAs) is the binary trend gate (`0` or `1`); Layer 2 is a continuous hyperbolic-tangent conviction dial (`1.0 + 0.45·tanh(L2 / 35)`). Layer 2 **never** buys a Stage 7/8 falling knife and **never** shorts a Stage 5 boom.
                - **Asset-Class Manipulative Polarity**: Rising nominal yields hurt Tech/Duration, *accompany* inflationary Commodity booms (`Energy`, `Copper`), and interact with Carry-Unwind dynamics in `JPY (FXY)` (where equity `VIX` spikes *help* long Yen). Each macro class uses its own causal manipulative function.
                - **Orthogonal `104W` Cognitive Stretch + Reflexive Choke Divergence**: Instead of double-counting Layer 1's `40W` gap, Pillar 3 measures 2-year (`104W`) secular equilibrium stretch, post-Stage-8 washout depth (`<-22%` 52W drawdown recovery), and **two-way feedback coupling**: when price is stretched (`>+1.1σ`) *while* its 13-week Financial Conditions Impulse (`Δ13W P1`) turns negative (`<-0.15`), the engine detects a **Reflexive Choke** ("the boom's own strength is tightening its liquidity") and trims size automatically before the Stage 7 break.
                """
            )

        st.divider()
        st.markdown(
            """
            ##### 📋 3-Minute Friday Afternoon Execution Routine
            1. **Open this Streamlit URL after Friday 4:00 PM ET** and click **⚡ Sync Live Market Data Now** in the sidebar.
            2. **Check Tab 1's Actionable Trade Ticket**: Any sleeve gated to `0%` (plus any Stage 6 / Layer-2 trim) sits in **`SGOV` / `BIL` (3-Month US T-Bills)**.
            3. **Rebalance only on Stage Gate changes or major (>2%) conviction shifts** on Friday close or Monday open—ignoring intra-week noise through Stage 3 Secondary Tests.
            """
        )


if auto_stream:
    @st.fragment(run_every="15m")
    def _auto_fragment():
        render_dashboard_body()
    _auto_fragment()
else:
    render_dashboard_body()
