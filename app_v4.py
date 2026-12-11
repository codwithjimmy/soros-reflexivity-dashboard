"""
Sorosian Reflexivity V4 — Clean Global Macro ETF Stack, Bond Clock, Factor Telemetry & Universe Ablator (`app_v4.py`).

Preserves Classic V2 (`app.py`, `v2_snapshot/`) and V3 (`app_v3.py`, `v3_snapshot/`) 100% untouched.
Deployable as a separate Streamlit app (`Main file path: app_v4.py`) or locally on `http://localhost:8504`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from daily_soros_cio import load_latest_memo, load_memo_history
from soros_engine import STAGE_META
from soros_v4_engine import (
    UNIVERSE_PRESETS,
    build_v4_llm_telemetry_packet,
    fetch_v4_layer3_intelligence,
    run_full_soros_v4_bundle,
    scan_v4_triple_lock_options,
)

st.set_page_config(
    page_title="Soros V4 · Global Macro Stack, Bond Clock & Factor Telemetry",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 2.5rem; max-width: 1460px; }
    .soros-banner {
        background: linear-gradient(135deg, rgba(19,27,46,0.96), rgba(15,23,42,0.92));
        border: 1px solid rgba(56,189,248,0.28);
        border-left: 4px solid #38bdf8;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .asset-card {
        background: rgba(19,27,46,0.84);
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


@st.cache_data(ttl=1800, show_spinner="Syncing V4 Global ETF Stack, CoinMetrics v4 & 32 St. Louis Fed (FRED) series...")
def load_cached_v4_bundle(universe_mode: str, base_scheme: str, stage_lens: str, live_fetch: bool = True) -> dict:
    return run_full_soros_v4_bundle(
        universe_mode=universe_mode,
        base_scheme=base_scheme,
        stage_lens=stage_lens,
        enable_live_fetch=live_fetch,
    )


@st.cache_data(ttl=14400, show_spinner="Reading StockData.org & Yahoo Finance headlines + cross-market ratios...")
def load_cached_v4_news(universe_mode: str, as_of: str, _live_assets: list, _asset_dfs: dict) -> dict:
    return fetch_v4_layer3_intelligence(_live_assets, _asset_dfs)


SCHEME_LABELS = {
    "macro_neutral": "Macro-Neutral Global (45% World Eq / 22% Bond-Cred / 23% Real / 10% BTC)",
    "four_pillar_parity": "Four-Pillar Parity (40% World Eq / 28% Bond-Cred / 24% Real / 8% BTC)",
    "equal_weight": "Pure Equal-Weight 1/N (Zero Handpicked Sleeve Weights)",
    "sqrt_vol": "Causal 1/√Vol Risk-Tempered Parity",
}

LENS_LABELS = {
    "secular": "Hierarchical Secular (104W/200W + 40W)",
    "tactical": "Tactical Swing Only (40W Anchor)",
}

DIAL_ENGINE_LABELS = {
    "v4_adaptive": "Soros V4 Adaptive (104W Empirical Factor Corr + MVRV<1 · Zero Hardcoded Signs)",
    "v2_spine": "Classic V2 Nominal Spine (Strict 40W Gate Only)",
}

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("### 🌍 Soros V4 · Clean Global Stack")
    st.caption(
        "**MECE World Coverage:** `SGOV` (0–3M T-Bill Cash Fortress) + `VOO, VXF, VGK, VPL, VWO` (100% of World Stocks, Zero Overlap) + "
        "`TLT, HYG` (Duration & Credit) + `GLD, DBC, BTC` (Gold, Broad Commodities & Bitcoin)."
    )

    if st.button("⚡ Sync Live Market & FRED Data Now", type="primary", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    auto_stream = st.toggle("Auto-refresh browser every 15 min", value=False)

    st.divider()
    st.markdown("### ⚖️ Universe, Engine & Sizing")
    selected_universe = st.selectbox(
        "Asset Universe Stack",
        options=list(UNIVERSE_PRESETS.keys()),
        format_func=lambda k: UNIVERSE_PRESETS[k]["label"],
        index=0,
        help=(
            "Default 10-Sleeve Clean Global Macro + Broad Commodities (DBC/PDBC) won the 64-year walk-forward & "
            "2021–2022 inflation-shock ablation audit while maximizing PCA diversification efficiency (32.5%). "
            "Use the dropdown to compare 9-Sleeve (No DBC), 11-Sleeve (+IEF), or 16-Sleeve (+6 US Sectors)."
        ),
    )
    selected_dial_engine = st.selectbox(
        "Layer 2 Conviction Dial Engine",
        options=list(DIAL_ENGINE_LABELS.keys()),
        format_func=lambda k: DIAL_ENGINE_LABELS[k],
        index=0,
    )
    selected_scheme = st.selectbox(
        "Base Sleeve Methodology",
        options=list(SCHEME_LABELS.keys()),
        format_func=lambda k: SCHEME_LABELS[k],
        index=0,
    )
    selected_lens = st.selectbox(
        "Cycle Stage Lens",
        options=list(LENS_LABELS.keys()),
        format_func=lambda k: LENS_LABELS[k],
        index=0,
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
    st.markdown("### 🗂️ Saved Version Lineup")
    st.caption(
        "• **Classic V2 (`app.py` / `v2_snapshot/`)** — Untouched\n"
        "• **14-Asset V3 (`app_v3.py` / `v3_snapshot/`)** — Untouched\n"
        "• **Global Stack V4 (`app_v4.py`)** — Active here"
    )


def render_v4_dashboard():
    bundle = load_cached_v4_bundle(selected_universe, selected_scheme, selected_lens, live_fetch=True)
    sync = bundle["sync_status"]
    fred_status = bundle["fred_status"]
    macro = bundle["macro"]
    bl = bundle["bond_liq"]
    bt = bundle["backtest"]

    use_v4_adapt = selected_dial_engine == "v4_adaptive"
    active_book = bundle["live_books"]["v4_adaptive" if use_v4_adapt else "v2_spine"]
    cash_pct = active_book["cash_pct"]
    risk_pct = active_book["risk_pct"]

    enriched_assets = []
    for a in bundle["live_assets"]:
        ac = dict(a)
        if use_v4_adapt:
            ac["active_l2_score"] = a["v4_adapt_l2_score"]
            ac["active_l2_mult"] = a["v4_adapt_l2_mult"]
            ac["active_target_wt_pct"] = a["v4_adapt_target_wt_pct"]
            ac["active_gate_str"] = a["v4_adapt_gate_note"]
        else:
            ac["active_l2_score"] = a["l2_v2_score"]
            ac["active_l2_mult"] = a["l2_v2_mult"]
            ac["active_target_wt_pct"] = a["v2_target_wt_pct"]
            ac["active_gate_str"] = a["v2_gate_note"]
        enriched_assets.append(ac)

    enriched_assets = sorted(enriched_assets, key=lambda x: (-x["active_target_wt_pct"], x["stage"], -x["pct_vs_40w"]))

    l3 = load_cached_v4_news(selected_universe, macro["as_of"], bundle["live_assets"], bundle["asset_dfs"])
    asset_news = l3.get("asset_news", {})
    opt_scan = scan_v4_triple_lock_options(bundle["live_assets"], bundle["asset_dfs"], macro, l3, float(portfolio_usd), cash_pct)

    liq_imp = bl["liquidity_impulse"]
    rates_now = bl["rates_now"]
    clocks = bl["clocks"]
    mf = bl["move_filter"]
    ftx = bl["factor_transmission"]

    # --- HEADER ---
    c_title, c_badge = st.columns([2.9, 1.6])
    with c_title:
        st.markdown("## 🌍 Soros Reflexivity V4 · Clean Global Macro Stack, Bond Clock & Factor Telemetry")
    with c_badge:
        yf_icon = "🟢 Live" if sync["live_synced"] else "🟡 Seed"
        fred_icon = f"FRED ({fred_status['updated_series']}/32)" if fred_status["fred_live_synced"] else "FRED (Seed)"
        sd_tag = f"StockData ({l3['stockdata_calls']}b)" if l3.get("stockdata_active") else "YF Wire"
        st.caption(
            f"**{yf_icon}** · Market: `{macro['as_of']}` · `{fred_icon}` · `{sd_tag}`  \n"
            f"Synced: `{macro['synced_at_utc']}` · On-Chain: `{macro['cm_as_of']}`"
        )

    # --- TOP QUANTITATIVE STATUS BANNER ---
    active_list = [a for a in enriched_assets if a["active_target_wt_pct"] > 0]
    active_desc = (
        ", ".join(
            f"<b>{a['short']} ({a['etf']}: {a['active_target_wt_pct']:.2f}% / ${portfolio_usd * a['active_target_wt_pct'] / 100:,.0f})</b>"
            for a in active_list
        )
        if active_list
        else "<b>None (0% Risk Sleeves)</b>"
    )

    st.markdown(
        f"""
        <div class="soros-banner" style="border-left-color:{liq_imp['color']};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:0.3rem;">
                <span class="pill" style="background:{liq_imp['color']}25; color:{liq_imp['color']}; border:1px solid {liq_imp['color']}55; font-size:0.8rem;">
                    {liq_imp['badge']}
                </span>
                <span style="font-size:0.8rem; color:#94a3b8;">
                    20D Curve: <b style="color:{clocks['20d']['color']};">{clocks['20d']['regime']}</b> &nbsp;·&nbsp;
                    Fisher: <b>10Y {rates_now['y10']:.2f}% = {rates_now['real_10y']:.2f}% TIPS + {rates_now['be_10y']:.2f}% BE</b> &nbsp;·&nbsp;
                    Corr Shifts (|13W−52W|≥0.35): <b>{len(ftx['regime_shifts_table'])} pairs</b>
                </span>
            </div>
            <div style="font-size:1.15rem; font-weight:700; margin:0.2rem 0 0.38rem 0; color:#f8fafc;">
                Hold {cash_pct:.2f}% (${portfolio_usd * cash_pct / 100:,.0f}) in SGOV / BIL (0–3M US T-Bills @ {macro['tbill']:.2f}%)
                &nbsp;+&nbsp; {risk_pct:.2f}% Active Sleeves: {active_desc}
            </div>
            <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.45;">
                <b>Live Macro Telemetry:</b> {liq_imp['telemetry_line']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 6 TOP KPI CARDS ---
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("SGOV 0–3M T-Bill Sweep", f"{cash_pct:.2f}%", f"${portfolio_usd * cash_pct / 100:,.0f} @ {macro['tbill']:.2f}%")
    k2.metric("Active Risk Sleeves", f"{risk_pct:.2f}%", f"{macro['breadth_bull_cnt']}/{macro['breadth_total']} > 40W Gate")
    k3.metric("Liquidity Composite (52W Z)", f"{liq_imp['composite_z']:+.2f}σ", f"13W Δ {liq_imp['composite_13w_dz']:+.2f}σ · NetLiq ${rates_now['net_fed_liq_t']:.2f}T")
    k4.metric("10Y Real Yield (TIPS)", f"{rates_now['real_10y']:.2f}%", f"10Y {rates_now['y10']:.2f}% − BE {rates_now['be_10y']:.2f}%")
    k5.metric("2s10s & HY Credit OAS", f"{rates_now['s_2s10s_bps']:+.0f} bps", f"{clocks['20d']['regime'][:16]} · OAS {rates_now['hy_oas']:.2f}%")
    k6.metric("BTC Cost-Basis (MVRV)", f"{macro['btc_mvrv']:.3f}×", f"Realized ${macro['btc_realized_px']:,.0f} ({macro['btc_mvrv_z4y']:+.2f}σ)")

    # --- 1-CLICK RAW QUANTITATIVE TELEMETRY PACKET FOR EXTERNAL LLM INTERPRETATION ---
    with st.expander("🤖 Copy Live V4 Raw Quantitative Telemetry for LLM Interpretation (1-Click Copy · Zero Hardcoded Narrative)", expanded=False):
        ec1, ec2, ec3, ec4 = st.columns([1.5, 1.3, 0.9, 0.9])
        with ec1:
            include_prompt_hdr = st.toggle("Include neutral first-principles LLM prompt header", value=True)
        with ec2:
            export_fmt = st.radio("Packet Format", ["Markdown", "JSON"], horizontal=True, label_visibility="collapsed")

        md_packet, json_packet = build_v4_llm_telemetry_packet(
            bundle,
            active_engine_key=selected_dial_engine,
            portfolio_usd=float(portfolio_usd),
            asset_news=asset_news,
            plumbing_l3=l3.get("plumbing", {}),
            include_prompt_header=include_prompt_hdr,
        )
        with ec3:
            st.download_button("⬇️ Download .md", data=md_packet, file_name=f"soros_v4_telemetry_{macro['as_of']}.md", mime="text/markdown", width="stretch")
        with ec4:
            st.download_button("⬇️ Download .json", data=json_packet, file_name=f"soros_v4_telemetry_{macro['as_of']}.json", mime="application/json", width="stretch")
        if export_fmt == "Markdown":
            st.code(md_packet, language="markdown")
        else:
            st.code(json_packet, language="json")

    alerts = [f"**{a['short']}**: {a['intraweek_alert']}" for a in enriched_assets if a["intraweek_alert"]]
    if alerts:
        st.info("**Intra-Week Tape Preview (Unconfirmed until Friday 4pm ET Close):**  " + "  |  ".join(alerts))

    tabs = st.tabs([
        "🎯 Live V4 Global Portfolio",
        "🌊 Liquidity & Macro Z-Scores",
        "🏦 Bond Curve, Fisher & 3-Clock",
        "🧬 Rolling Factor Correlations",
        "🧪 Universe & Sector ETF Ablation",
        "⚡ V4 Triple-Lock Options",
        "🔄 Soros Cycle Map & Inspector",
        "📰 News Divergence & Soros Memo",
        "📈 64-Yr Walk-Forward Audit",
    ])

    # ==================== TAB 1: LIVE V4 GLOBAL PORTFOLIO ====================
    with tabs[0]:
        col_chart, col_ticket = st.columns([1.6, 1.4])
        with col_chart:
            st.markdown(f"#### Target Weight Today vs. Base Sleeve (`{UNIVERSE_PRESETS[selected_universe]['label'].split('(')[0].strip()}`)")
            names_plot = ["SGOV (0–3M T-Bills)"] + [a["short"] for a in enriched_assets]
            target_plot = [cash_pct] + [a["active_target_wt_pct"] for a in enriched_assets]
            base_plot = [0.0] + [a["base_wt_pct"] for a in enriched_assets]

            fig_alloc = go.Figure()
            fig_alloc.add_trace(go.Bar(y=names_plot[::-1], x=base_plot[::-1], name="Normal 1.0× Bull Base %", orientation="h", marker_color="rgba(148,163,184,0.28)"))
            fig_alloc.add_trace(
                go.Bar(
                    y=names_plot[::-1], x=target_plot[::-1], name="Live Target Weight %", orientation="h",
                    marker_color=["#38bdf8" if "SGOV" in n else "#34d399" for n in names_plot[::-1]],
                    text=[f"{v:.2f}%" if v > 0 else "" for v in target_plot[::-1]], textposition="outside",
                )
            )
            fig_alloc.update_layout(
                barmode="overlay", height=435, margin=dict(l=10, r=45, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", y=1.06, x=0),
                xaxis=dict(title="Portfolio Weight (%)", gridcolor="rgba(148,163,184,0.12)", ticksuffix="%"),
                yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig_alloc, width="stretch")

        with col_ticket:
            st.markdown(f"#### Actionable V4 ETF Trade Ticket (${portfolio_usd:,.0f} Portfolio)")
            ticket_rows = [{
                "Sleeve": "0–3M US Treasury Bills",
                "ETF": f"SGOV / BIL ({macro['tbill']:.2f}%)",
                "Soros Stage": "Cash Fortress",
                "Gate / Dial": "Sweep",
                "Target %": f"{cash_pct:.2f}%",
                "Target $": f"${portfolio_usd * cash_pct / 100:,.0f}",
            }]
            for a in enriched_assets:
                if a["active_target_wt_pct"] > 0:
                    ticket_rows.append({
                        "Sleeve": a["short"],
                        "ETF": a["etf"],
                        "Soros Stage": a["stage_short"],
                        "Gate / Dial": f"{a['active_gate_str']} · {a['active_l2_mult']:.2f}×",
                        "Target %": f"{a['active_target_wt_pct']:.2f}%",
                        "Target $": f"${portfolio_usd * a['active_target_wt_pct'] / 100:,.0f}",
                    })
            st.dataframe(pd.DataFrame(ticket_rows), width="stretch", hide_index=True)

            st.markdown("##### 👀 Closest `40W Gate` Reclaim Watchlist (Total-Return Friday Close Distance)")
            watch = sorted([a for a in enriched_assets if a["l1_gate"] == 0], key=lambda x: -x["pct_vs_40w"])[:5]
            watch_rows = [{
                "Sleeve": w["short"],
                "ETF": w["etf"],
                "Live Px": w["fmt_price"].split("(")[0].strip(),
                "40W Px": w["fmt_ma40"],
                "TR vs 40W": f"{w['pct_vs_40w']:+.2f}%",
                "Top 52W Corr": w["emp_top_52w"].split(",")[0],
                "Next Dial": f"{w['active_l2_mult']:.2f}×",
            } for w in watch]
            st.dataframe(pd.DataFrame(watch_rows), width="stretch", hide_index=True)

        st.markdown("#### Complete V4 Global Macro Quantitative Telemetry & Empirical Factor Matrix")
        matrix_df = pd.DataFrame([
            {
                "Sleeve": a["short"],
                "ETF": a["etf"],
                "Category": a["category"],
                "Live Price": a["fmt_price"],
                "40W Px MA": a["fmt_ma40"],
                "TR vs 40W %": a["pct_vs_40w"],
                "TR vs 200W %": a["pct_vs_200w"],
                "Soros Stage": a["stage_short"],
                "Gate": a["active_gate_str"],
                "4W %": a["ret_4w_pct"],
                "13W %": a["ret_13w_pct"],
                "52W %": a["ret_52w_pct"],
                "Top 52W Macro Corr": a["emp_top_52w"].split(",")[0],
                "Top 13W Macro Corr": a["emp_top_13w"],
                "V4 Adapt L2": a["v4_adapt_l2_score"],
                "Active Dial": f"{a['active_l2_mult']:.2f}×",
                "L3 News": asset_news.get(a["key"], {}).get("badge", "—"),
                "Target %": a["active_target_wt_pct"],
                "Target $": round(portfolio_usd * a["active_target_wt_pct"] / 100.0, 0),
            }
            for a in enriched_assets
        ])
        st.dataframe(
            matrix_df,
            width="stretch",
            hide_index=True,
            column_config={
                "TR vs 40W %": st.column_config.NumberColumn("TR vs 40W %", format="%+.2f%%"),
                "TR vs 200W %": st.column_config.NumberColumn("TR vs 200W %", format="%+.1f%%"),
                "4W %": st.column_config.NumberColumn("4W %", format="%+.1f%%"),
                "13W %": st.column_config.NumberColumn("13W %", format="%+.1f%%"),
                "52W %": st.column_config.NumberColumn("52W %", format="%+.1f%%"),
                "V4 Adapt L2": st.column_config.NumberColumn("V4 Adapt L2", format="%+.1f"),
                "Target %": st.column_config.NumberColumn("Target %", format="%.2f%%"),
                "Target $": st.column_config.NumberColumn("Target $", format="$%,.0f"),
            },
        )

        st.markdown("#### Per-Sleeve Empirical Telemetry & Rolling Factor Correlation Cards")
        cat_opts = ["All Sleeves"] + sorted({a["category"] for a in enriched_assets})
        cat_filter = st.segmented_control("Filter Macro Pillar", options=cat_opts, default="All Sleeves")
        filtered_cards = [a for a in enriched_assets if (cat_filter in (None, "All Sleeves") or a["category"] == cat_filter)]
        c_left, c_right = st.columns(2)
        for idx_card, a in enumerate(filtered_cards):
            target_col = c_left if idx_card % 2 == 0 else c_right
            gate_bg = "rgba(52,211,153,0.18)" if a["active_target_wt_pct"] > 0 else "rgba(148,163,184,0.15)"
            gate_fg = "#34d399" if a["active_target_wt_pct"] > 0 else "#cbd5e1"
            n_info = asset_news.get(a["key"], {})
            l3_badge = n_info.get("badge", "")
            l3_col = n_info.get("color", "#94a3b8")
            c52, c13 = a["corr_52w"], a["corr_13w"]
            with target_col:
                st.markdown(
                    f"""
                    <div class="asset-card" style="border-left: 4px solid {a['stage_color']};">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:4px; margin-bottom:0.28rem;">
                            <div>
                                <span style="font-weight:700; font-size:1.01rem; color:#f8fafc;">{a['name']}</span>
                                <span style="color:#94a3b8; font-size:0.8rem;"> · {a['etf']}</span>
                            </div>
                            <div>
                                <span class="pill" style="background:{a['stage_color']}25; color:{a['stage_color']}; border:1px solid {a['stage_color']}55;">
                                    {a['stage_short']}
                                </span>
                                <span class="pill" style="background:{gate_bg}; color:{gate_fg};">
                                    {a['active_gate_str']} · {a['active_target_wt_pct']:.2f}% (${portfolio_usd * a['active_target_wt_pct'] / 100:,.0f})
                                </span>
                            </div>
                        </div>
                        <div style="font-size:0.76rem; color:#94a3b8; margin-bottom:0.3rem;">
                            <b>{a['instrument_type']}</b> · {a['cashflow_structure']}
                        </div>
                        <div style="font-size:0.79rem; color:#cbd5e1; margin-bottom:0.32rem;">
                            Px: <b style="color:#f8fafc;">{a['fmt_price']}</b> |
                            40W: <b>{a['fmt_ma40']}</b> (TR {a['pct_vs_40w']:+.2f}%) |
                            200W: {a['fmt_ma200']} ({a['pct_vs_200w']:+.1f}%) |
                            Ret 4W/13W/52W: <b>{a['ret_4w_pct']:+.1f}% / {a['ret_13w_pct']:+.1f}% / {a['ret_52w_pct']:+.1f}%</b>
                        </div>
                        <div style="font-size:0.78rem; color:#cbd5e1; background:rgba(15,23,42,0.55); border-radius:7px; padding:0.45rem 0.6rem; margin-bottom:0.32rem; line-height:1.45;">
                            <b>Rolling Corr (52W → 13W):</b>
                            ΔTIPS <code>{c52['d_real10_bps']:+.2f}→{c13['d_real10_bps']:+.2f}</code> ·
                            ΔBE <code>{c52['d_be10_bps']:+.2f}→{c13['d_be10_bps']:+.2f}</code> ·
                            Δ2s10s <code>{c52['d_2s10s_bps']:+.2f}→{c13['d_2s10s_bps']:+.2f}</code> ·
                            ΔDXY <code>{c52['d_dxy_pct']:+.2f}→{c13['d_dxy_pct']:+.2f}</code> ·
                            ΔCredit <code>{c52['d_credit_pct']:+.2f}→{c13['d_credit_pct']:+.2f}</code> ·
                            VOO <code>{c52['ret_voo_pct']:+.2f}</code> · TLT <code>{c52['ret_tlt_pct']:+.2f}</code>
                        </div>
                        <div style="font-size:0.78rem; color:#dbeafe; line-height:1.38;">
                            <b>Active 13W−52W Corr Shifts:</b> {a['emp_shifts']} &nbsp;·&nbsp;
                            <b>L2:</b> V2 <code>{a['l2_v2_score']:+.1f}</code> | V4 Adaptive <code>{a['v4_adapt_l2_score']:+.1f}</code> (Δ <code>{a['v4_adapt_l2_delta']:+.1f}</code>)
                        </div>
                        {f'<div style="font-size:0.75rem; color:#94a3b8; margin-top:0.28rem;"><b style="color:{l3_col};">{l3_badge}</b> (News Sent {n_info.get("sentiment",0):+.2f} · 5D Px {n_info.get("ret_5d",0):+.1f}%)</div>' if l3_badge else ''}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ==================== TAB 2: GLOBAL LIQUIDITY & STANDARDIZED MACRO Z-SCORES ====================
    with tabs[1]:
        st.markdown("#### 🌊 Global Liquidity Accounting, Composite Z-Score & 23-Series Macro Telemetry")
        d_cols = st.columns(2)
        for idx_d, dc in enumerate(bl["domain_cards"]):
            with d_cols[idx_d % 2]:
                st.markdown(
                    f"""
                    <div class="asset-card" style="border-top: 3px solid {dc['color']};">
                        <div style="font-weight:800; font-size:0.95rem; color:#f8fafc; margin-bottom:0.28rem;">{dc['title']}</div>
                        <div style="font-size:0.84rem; color:#38bdf8; font-weight:700; margin-bottom:0.25rem;">{dc['primary']}</div>
                        <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.4;">{dc['secondary']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        ac1, ac2, ac3 = st.columns(3)
        ba = bl["btc_accounting"]
        fc_s = bl["fiscal_clock"]
        with ac1:
            comp_items = " · ".join(f"{k.split('(')[0].strip()}: <b>{v:+.2f}σ</b>" for k, v in liq_imp["components"].items())
            st.markdown(
                f"""
                <div class="asset-card" style="border-left:4px solid {liq_imp['color']}; height:100%;">
                    <div style="font-size:0.75rem; text-transform:uppercase; color:#94a3b8; font-weight:700;">52W Macro Liquidity Composite Z</div>
                    <div style="font-size:0.98rem; font-weight:800; color:{liq_imp['color']}; margin:0.25rem 0;">
                        Composite {liq_imp['composite_z']:+.2f}σ · 13W Δ {liq_imp['composite_13w_dz']:+.2f}σ ({liq_imp['composite_20y_pct']:.0f}th Pct)
                    </div>
                    <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.42;">{comp_items}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ac2:
            btc_col = "#34d399" if ba["below_realized_identity"] else "#38bdf8"
            st.markdown(
                f"""
                <div class="asset-card" style="border-left:4px solid {btc_col}; height:100%;">
                    <div style="font-size:0.75rem; text-transform:uppercase; color:#94a3b8; font-weight:700;">BTC On-Chain Cost-Basis Identity (MVRV)</div>
                    <div style="font-size:0.98rem; font-weight:800; color:{btc_col}; margin:0.25rem 0;">
                        Spot ${ba['spot_usd']:,.0f} ÷ Realized ${ba['realized_px_100x']:,.0f} = {ba['mvrv']:.3f}× ({ba['pct_vs_realized']:+.1f}%)
                    </div>
                    <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.42;">
                        Dynamic Multiples: <b>0.85× = ${ba['band_085x_rp']:,.0f}</b> · <b>0.75× = ${ba['band_075x_rp']:,.0f}</b> · <b>1.50× = ${ba['band_150x_rp']:,.0f}</b><br>
                        4Y Log-MVRV Z: <b>{ba['mvrv_z4y']:+.2f}σ</b> · All-History Percentile: <b>{ba['mvrv_all_hist_pct']:.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ac3:
            st.markdown(
                f"""
                <div class="asset-card" style="border-left:4px solid #a78bfa; height:100%;">
                    <div style="font-size:0.75rem; text-transform:uppercase; color:#94a3b8; font-weight:700;">Sovereign Domar Debt Identity (R − G, {fc_s['as_of_qtr']})</div>
                    <div style="font-size:0.98rem; font-weight:800; color:#a78bfa; margin:0.25rem 0;">
                        Debt ${fc_s['gross_debt_trillions']:.2f}T ({fc_s['debt_to_gdp_pct']:.1f}% GDP) · R {fc_s['eff_coupon_r_pct']:.2f}% vs 10Y {fc_s['marginal_10y_pct']:.2f}%
                    </div>
                    <div style="font-size:0.80rem; color:#cbd5e1; line-height:1.42;">
                        Nom GDP YoY <b>G = {fc_s['nom_gdp_yoy_g_pct']:.2f}%</b> · Avg <b>R−G = {fc_s['r_minus_g_pct']:+.2f}%</b> · Marginal <b>10Y−G = {fc_s['marginal_r_minus_g_pct']:+.2f}%</b><br>
                        Interest: <b>${fc_s['annualized_interest_b']:,.0f}B</b> = <b>{fc_s['gross_int_pct_cur_tax']:.1f}%</b> of Federal Tax Receipts
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.dataframe(
            pd.DataFrame(bl["macro_telemetry_table"]),
            width="stretch",
            hide_index=True,
            height=500,
            column_config={
                "1Y Z-Score": st.column_config.NumberColumn(format="%+.2fσ"),
                "10Y Pct %": st.column_config.NumberColumn(format="%.0f%%"),
            },
        )

        lc_sub = bl["liq_comp_df"].dropna(subset=["composite_z"]).tail(261)
        fig_netliq = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.52, 0.48],
            subplot_titles=(
                "Net Fed USD Liquidity ($ Trillions = WALCL − TGA − ON RRP)",
                "52-Week Macro Liquidity Composite Z-Score (>0 = Easing vs 1Y History, <0 = Tightening)",
            ),
        )
        fig_netliq.add_trace(go.Scatter(x=lc_sub.index, y=lc_sub["net_fed_liq_t"], name="Net Fed Liquidity ($T)", line=dict(color="#38bdf8", width=2.3), fill="tozeroy", fillcolor="rgba(56,189,248,0.12)"), row=1, col=1)
        fig_netliq.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8", row=2, col=1)
        fig_netliq.add_trace(go.Scatter(x=lc_sub.index, y=lc_sub["composite_z"], name="52W Composite Z", line=dict(color="#34d399", width=2.1)), row=2, col=1)
        fig_netliq.update_yaxes(ticksuffix="T", tickprefix="$", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_netliq.update_yaxes(ticksuffix="σ", gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_netliq.update_layout(height=400, margin=dict(l=10, r=10, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", showlegend=False)
        st.plotly_chart(fig_netliq, width="stretch")

    # ==================== TAB 3: BOND CURVE, FISHER & 3-CLOCK ====================
    with tabs[2]:
        st.markdown("#### 🏦 Treasury Yield Curve Geometry, Fisher Identity & `5D / 20D / 60D` + `MOVE / 16` Telemetry")
        ck1, ck2, ck3, ck4 = st.columns(4)
        for col_w, title_w, ck_obj in [
            (ck1, "⏱️ 5-Day Curve Geometry", clocks["5d"]),
            (ck2, "🎯 20-Day Curve Geometry", clocks["20d"]),
            (ck3, "🏛️ 60-Day Curve Geometry", clocks["60d"]),
        ]:
            with col_w:
                st.markdown(
                    f"""
                    <div class="asset-card" style="border-top:3px solid {ck_obj['color']}; height:100%;">
                        <div style="font-size:0.74rem; color:#94a3b8; font-weight:700; text-transform:uppercase;">{title_w}</div>
                        <div style="font-size:1.02rem; font-weight:800; color:{ck_obj['color']}; margin:0.22rem 0;">{ck_obj['regime']}</div>
                        <div style="font-size:0.77rem; color:#e2e8f0; margin-bottom:0.25rem;"><b>{ck_obj['mechanics']}</b></div>
                        <div style="font-size:0.76rem; color:#cbd5e1; line-height:1.38;">Cross-Market: {ck_obj['cross_deltas']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        with ck4:
            fr = bl["fisher"]
            st.markdown(
                f"""
                <div class="asset-card" style="border-top:3px solid {fr['color']}; height:100%;">
                    <div style="font-size:0.74rem; color:#94a3b8; font-weight:700; text-transform:uppercase;">🔬 20D Fisher Decomposition</div>
                    <div style="font-size:0.98rem; font-weight:800; color:{fr['color']}; margin:0.22rem 0;">{fr['name']}</div>
                    <div style="font-size:0.77rem; color:#e2e8f0; margin-bottom:0.25rem;">
                        <b>10Y {rates_now['y10']:.2f}% = {rates_now['real_10y']:.2f}% TIPS + {rates_now['be_10y']:.2f}% BE</b>
                    </div>
                    <div style="font-size:0.76rem; color:#cbd5e1; line-height:1.38;">{fr['summary']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.info(
            f"**📏 Exact `MOVE / 16` Implied Volatility Scaling (`MOVE = {mf['move']:.1f}`, `√256 = 16`):**  "
            f"1-Day `1σ` = **`±{mf['sigma_1d_bps']:.2f} bps`**  ·  "
            f"5-Day `1σ` = **`±{mf['sigma_5d_bps']:.1f} bps`**  ·  "
            f"20-Day `1σ` = **`±{mf['sigma_20d_bps']:.1f} bps`** (`1.5σ = ±{mf['trigger_15_20d_bps']:.1f} bps`, `2.0σ = ±{mf['trigger_20_20d_bps']:.1f} bps`)  ·  "
            f"60-Day `1σ` = **`±{mf['sigma_60d_bps']:.1f} bps`**."
        )

        lb_df = pd.DataFrame(bl["lookback_table"]).drop(columns=["key", "raw_live"])
        st.dataframe(
            lb_df,
            width="stretch",
            hide_index=True,
            column_config={
                "5D Δ": st.column_config.NumberColumn("5D Δ (bp)", format="%+.1f"),
                "20D Δ": st.column_config.NumberColumn("20D Δ (bp)", format="%+.1f"),
                "60D Δ": st.column_config.NumberColumn("60D Δ (bp)", format="%+.1f"),
                "1Y Δ": st.column_config.NumberColumn("1Y Δ (bp)", format="%+.1f"),
                "20D MOVE-σ": st.column_config.NumberColumn(format="%+.2fσ"),
                "1Y Z-Score": st.column_config.NumberColumn(format="%+.2fσ"),
                "10Y Pct %": st.column_config.NumberColumn(format="%.0f%%"),
                "60D Pos %": st.column_config.NumberColumn(format="%.0f%%"),
            },
        )

        bc_left, bc_right = st.columns([1.08, 1.42])
        with bc_left:
            cs = bl["curve_snapshots"]
            fig_yc = go.Figure()
            fig_yc.add_trace(go.Scatter(x=cs["tenors"], y=cs["60D Ago"], mode="lines+markers", name="60D Ago", line=dict(color="#64748b", width=1.6, dash="dot")))
            fig_yc.add_trace(go.Scatter(x=cs["tenors"], y=cs["20D Ago"], mode="lines+markers", name="20D Ago", line=dict(color="#f59e0b", width=1.9, dash="dash")))
            fig_yc.add_trace(go.Scatter(x=cs["tenors"], y=cs["5D Ago"], mode="lines+markers", name="5D Ago", line=dict(color="#a78bfa", width=1.8, dash="dot")))
            fig_yc.add_trace(go.Scatter(x=cs["tenors"], y=cs["Today"], mode="lines+markers", name="Live Today", line=dict(color="#38bdf8", width=3.2), marker=dict(size=9)))
            fig_yc.update_layout(
                title="US Treasury Curve (Today vs 5D / 20D / 60D Ago)", height=400, margin=dict(l=10, r=10, t=35, b=15),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)",
                yaxis=dict(title="Yield (%)", ticksuffix="%", gridcolor="rgba(148,163,184,0.12)"),
                legend=dict(orientation="h", y=1.12, x=0),
            )
            st.plotly_chart(fig_yc, width="stretch")

        with bc_right:
            b_hist = bl["bond_df"].dropna(subset=["y10", "fisher_real_10y"]).tail(756)
            fig_fish = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.58, 0.42],
                subplot_titles=("Fisher Identity: 10Y Nominal = 10Y TIPS Real + 10Y Breakeven (%)", "2s10s Curve Slope & 2Y−EFFR Spread (bps)"),
            )
            fig_fish.add_trace(go.Scatter(x=b_hist.index, y=b_hist["y10"], name="10Y Nominal", line=dict(color="#f8fafc", width=2.1)), row=1, col=1)
            fig_fish.add_trace(go.Scatter(x=b_hist.index, y=b_hist["fisher_real_10y"], name="10Y TIPS Real", line=dict(color="#f87171", width=2.2)), row=1, col=1)
            fig_fish.add_trace(go.Scatter(x=b_hist.index, y=b_hist["be_10y_eff"], name="10Y Breakeven", line=dict(color="#34d399", width=1.9, dash="dot")), row=1, col=1)
            fig_fish.add_trace(go.Scatter(x=b_hist.index, y=b_hist["s_2s10s_bps"], name="2s10s (bps)", line=dict(color="#38bdf8", width=2.0), fill="tozeroy", fillcolor="rgba(56,189,248,0.10)"), row=2, col=1)
            fig_fish.add_trace(go.Scatter(x=b_hist.index, y=b_hist["s_2y_effr_bps"], name="2Y−EFFR (bps)", line=dict(color="#a78bfa", width=1.5, dash="dot")), row=2, col=1)
            fig_fish.add_hline(y=0, line_dash="dash", line_color="#f59e0b", row=2, col=1)
            fig_fish.update_layout(height=400, margin=dict(l=10, r=10, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)", legend=dict(orientation="h", y=1.11, x=0))
            st.plotly_chart(fig_fish, width="stretch")

        st.markdown("##### 📊 Empirical Forward Annualized Returns by 20D Curve Quadrant (V4 Sleeves, Next-Monday Execution)")
        cond_era = st.radio(
            "Conditioning Sample Window",
            options=["50-Year Full History (1976–Present)", "Recent 3-Year Regime (Trailing 156W — Detects Regime Shifts)"],
            horizontal=True,
        )
        cond_df = pd.DataFrame(bt["conditional_curve_50y"] if cond_era.startswith("50-Year") else bt["conditional_curve_3y"])
        num_cols = {c: st.column_config.NumberColumn(c, format="%+.1f%%") for c in cond_df.columns if c not in ("20D Curve Quadrant", "Sample Wks")}
        st.dataframe(cond_df, width="stretch", hide_index=True, column_config=num_cols)

    # ==================== TAB 4: ROLLING EMPIRICAL FACTOR CORRELATIONS ====================
    with tabs[3]:
        st.markdown("#### 🧬 Empirical Rolling Factor Correlations (`13W` vs. `52W` vs. `104W`) Across V4 Global Sleeves")
        hm_mode = st.radio(
            "Correlation Matrix View",
            options=[
                "52-Week Rolling Correlation (1-Year Baseline ρ)",
                "13-Week Rolling Correlation (1-Quarter Tactical ρ)",
                "Regime-Shift Delta Matrix (13W ρ minus 52W ρ)",
            ],
            horizontal=True,
        )
        df_52 = pd.DataFrame(ftx["corr_52w_table"])
        df_13 = pd.DataFrame(ftx["corr_13w_table"])
        f_cols = ftx["factor_labels"]
        y_assets = [f"{r['Asset']} ({r['Stage']})" for r in ftx["corr_52w_table"]]

        if hm_mode.startswith("52-Week"):
            z_mat = df_52[f_cols].values
        elif hm_mode.startswith("13-Week"):
            z_mat = df_13[f_cols].values
        else:
            z_mat = np.round(df_13[f_cols].values - df_52[f_cols].values, 2)

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_mat[::-1], x=f_cols, y=y_assets[::-1], zmin=-1.0, zmax=1.0,
                colorscale=[[0.0, "#ef4444"], [0.25, "#fb923c"], [0.5, "#1e293b"], [0.75, "#38bdf8"], [1.0, "#10b981"]],
                text=np.vectorize(lambda v: f"{v:+.2f}")(z_mat[::-1]), texttemplate="%{text}", textfont={"size": 11},
                colorbar=dict(title="ρ"),
            )
        )
        fig_hm.update_layout(height=470, margin=dict(l=10, r=10, t=25, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)")
        st.plotly_chart(fig_hm, width="stretch")

        st.markdown("##### ⚡ Active Macro Factor Correlation Shifts (`|13W ρ − 52W ρ| ≥ 0.35`)")
        if ftx["regime_shifts_table"]:
            st.dataframe(
                pd.DataFrame(ftx["regime_shifts_table"]),
                width="stretch", hide_index=True, height=320,
                column_config={
                    "104W Corr (2Y)": st.column_config.NumberColumn(format="%+.2f"),
                    "52W Corr (1Y)": st.column_config.NumberColumn(format="%+.2f"),
                    "13W Corr (1Q)": st.column_config.NumberColumn(format="%+.2f"),
                    "Shift (13W − 52W)": st.column_config.NumberColumn(format="%+.2f"),
                },
            )

        st.markdown("##### 📈 Multi-Decade Rolling Cross-Asset Correlation History (`52-Week Rolling ρ`)")
        rc_ts = ftx["regime_corr_ts"].tail(1305)
        fig_rc = go.Figure()
        fig_rc.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
        fig_rc.add_trace(go.Scatter(x=rc_ts.index, y=rc_ts["voo_tlt_52w"], name="VOO vs TLT (Stock–Bond Corr)", line=dict(color="#38bdf8", width=2.2)))
        fig_rc.add_trace(go.Scatter(x=rc_ts.index, y=rc_ts["gold_real10_52w"], name="GLD vs Δ10Y TIPS Real Yield", line=dict(color="#f59e0b", width=2.0)))
        fig_rc.add_trace(go.Scatter(x=rc_ts.index, y=rc_ts["btc_real10_52w"], name="BTC vs Δ10Y TIPS Real Yield", line=dict(color="#a78bfa", width=1.8, dash="dot")))
        fig_rc.add_trace(go.Scatter(x=rc_ts.index, y=rc_ts["dbc_be10_52w"], name="DBC Commodities vs Δ10Y Breakeven", line=dict(color="#34d399", width=1.8, dash="dash")))
        fig_rc.update_layout(
            height=350, margin=dict(l=10, r=10, t=15, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)",
            yaxis=dict(title="52W Correlation (ρ)", range=[-1.0, 1.0], gridcolor="rgba(148,163,184,0.12)"),
            legend=dict(orientation="h", y=1.15, x=0),
        )
        st.plotly_chart(fig_rc, width="stretch")

    # ==================== TAB 5: UNIVERSE & SECTOR ETF ABLATION PROOF ====================
    with tabs[4]:
        st.markdown("#### 🧪 Empirical Universe Ablation: `Broad Commodities (DBC)` vs. `Belly Bonds (IEF)` vs. `US Sector ETFs`")
        st.caption(
            "Strict zero-hindsight walk-forward test (`2000–2026` Blind OOS, `2011–2026` Modern, and `2021–2022` Inflation Shock) "
            "answering: **1) Should we add a main Commodities ETF (`DBC / PDBC`)?** and **2) Do US Sector ETFs (`XLK, SMH, XLE, XLF, XLV, XLI, XLU`) help or hurt?**"
        )

        ab_df = pd.DataFrame(bt["ablation_table"])
        st.dataframe(
            ab_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Diversif. Eff %": st.column_config.NumberColumn(format="%.1f%%"),
                "1/N OOS (2000–26) CAGR": st.column_config.NumberColumn(format="%.2f%%"),
                "Macro-Neutral OOS CAGR": st.column_config.NumberColumn(format="%.2f%%"),
                "Macro-Neutral OOS MaxDD": st.column_config.NumberColumn(format="%.2f%%"),
                "2021–22 Inflation Shock CAGR": st.column_config.NumberColumn(format="%+.2f%%"),
                "2021–22 Inflation MaxDD": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

        c_ab1, c_ab2 = st.columns(2)
        with c_ab1:
            fig_pca = go.Figure()
            fig_pca.add_trace(
                go.Bar(
                    x=ab_df["PCA Indep. Bets (N_eff)"],
                    y=[r.split("(")[0].strip() for r in ab_df["Candidate Universe (+ SGOV T-Bill Sweep)"]][::-1],
                    orientation="h",
                    marker_color=["#ef4444", "#fb923c", "#38bdf8", "#94a3b8", "#34d399"],
                    text=[f"N_eff = {v:.2f} ({e:.1f}% eff)" for v, e in zip(ab_df["PCA Indep. Bets (N_eff)"][::-1], ab_df["Diversif. Eff %"][::-1])],
                    textposition="outside",
                )
            )
            fig_pca.update_layout(
                title="PCA Effective Independent Macro Bets (N_eff) & Diversification Efficiency",
                height=340, margin=dict(l=10, r=60, t=40, b=15),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)",
                xaxis=dict(title="True Orthogonal Macro Dimensions (PCA Participation Ratio)", range=[0, 4.4]),
            )
            st.plotly_chart(fig_pca, width="stretch")

        with c_ab2:
            fig_ew_sh = go.Figure()
            fig_ew_sh.add_trace(
                go.Bar(
                    x=ab_df["1/N OOS Sharpe"][::-1],
                    y=[r.split("(")[0].strip() for r in ab_df["Candidate Universe (+ SGOV T-Bill Sweep)"]][::-1],
                    orientation="h",
                    marker_color=["#ef4444", "#fb923c", "#38bdf8", "#34d399", "#34d399"],
                    text=[f"Sharpe {v:.2f} ({c:.2f}% CAGR)" for v, c in zip(ab_df["1/N OOS Sharpe"][::-1], ab_df["1/N OOS (2000–26) CAGR"][::-1])],
                    textposition="outside",
                )
            )
            fig_ew_sh.update_layout(
                title="Pure 1/N Equal-Weight Blind OOS Sharpe (2000–2026 · Zero Handpicked Weights)",
                height=340, margin=dict(l=10, r=70, t=40, b=15),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)",
                xaxis=dict(title="Out-of-Sample Sharpe Ratio (Net of T-Bills & Friction)", range=[0, 1.35]),
            )
            st.plotly_chart(fig_ew_sh, width="stretch")

        st.info(
            "**Empirical Findings From the 64-Year Ablation Tournament:**\n"
            "1. **YES to Adding 1 Broad Diversified Commodities ETF (`DBC / PDBC`):** Increases true PCA independent bets from `2.92 → 3.25` (+11% orthogonal inflation/supply coverage), "
            "lifts `2000–2026` Blind OOS Macro-Neutral Sharpe to **`1.08`** (`Calmar 0.99`, `MaxDD -13.35%` vs `-13.83%` without `DBC`), and **more than triples return while cutting drawdown during the `2021–2022` inflation/rate-hike shock** when stocks, `TLT`, and `BTC` all fell together.\n"
            "2. **NO to Adding US Sector ETFs (`XLK, SMH, XLE, XLF, XLV, XLI, XLU`):** Because `VOO + VXF` already own 100% of US equities with zero overlap, bolting on 3–6 US sector ETFs **shrinks** PCA independent bets (`3.25 → 3.09`, dropping diversification efficiency from `32.5% → 19.3%`) and **degrades unbiased `1/N` Equal-Weight OOS Sharpe (`1.05 → 0.91–0.96`)** by double-counting US equity beta.\n"
            "3. **`SGOV + TLT + HYG` Barbell Needs No Middle Bond (`IEF`):** Because `SGOV` (`0–3M T-Bills`) sweeps `0%–100%` of gated risk with zero duration loss and `TLT` (`20+Y`) provides maximum convexity in deflationary Bull Flatteners/Steepeners, adding `IEF` (`7–10Y`) lowers `2000–2026` CAGR by `-80 bps/yr` (`13.19% → 12.39%`) without improving Macro-Neutral Sharpe."
        )

    # ==================== TAB 6: V4 TRIPLE-LOCK OPTION PLAYS ====================
    with tabs[5]:
        st.markdown("#### ⚡ Soros V4 Anti-Hindsight Triple-Lock Option Engine (75-DTE ATM-Anchored Call Debit Spreads)")
        oc1, oc2, oc3, oc4 = st.columns(4)
        oc1.metric("Annual SGOV Yield Pool", f"${opt_scan['annual_tbill_yield_usd']:,.0f} / yr", f"${opt_scan['quarterly_tbill_yield_usd']:,.0f} / qtr @ {macro['tbill']:.2f}%")
        oc2.metric("Target Risk Cap Per Trade", f"${opt_scan['per_trade_risk_cap_usd']:,.0f}", "0.50% cap (~6 wks SGOV interest)")
        oc3.metric("🟢 3/3 Actionable Spreads", f"{opt_scan['actionable_count']}", "All 3 locks open")
        oc4.metric("🟡 2/3 Coiled Spreads", f"{opt_scan['stalking_count']}", "Awaiting Lock 2 floor")

        all_setups = opt_scan.get("setups", [])
        if all_setups:
            opt_df = pd.DataFrame([{
                "Status": s["status_badge"], "Playbook": s["playbook"], "Option Chain": s["opt_tkr"],
                "V4 Sleeve": s["short"], "Spot $": s["spot"], "200D Baton $": s["ma40_etf"], "2D Stop $": s["stop_price"],
                "75-DTE ATM Spread Ticket": s["spread"]["ticket_str"], "Est Debit": s["spread"]["debit"],
                "Qty": s["contracts"], "Max Risk $": s["total_risk_usd"], "Max Value $": s["total_max_value_usd"],
                "Payout": f"{s['spread']['payout_mult']:.2f}×", "Lock 1 (Sigma)": s["lock1_label"],
                "Lock 2 (Floor)": s["lock2_label"], "Exact Trigger / Action": s["trigger_needed"],
            } for s in all_setups])
            st.dataframe(opt_df, width="stretch", hide_index=True)

    # ==================== TAB 7: SOROS CYCLE MAP & ASSET INSPECTOR ====================
    with tabs[6]:
        st.markdown("#### Live V4 Global Macro Placement on the Sorosian Boom-Bust Reflexivity Curve")
        curve_x = [2, 11, 23, 31, 35, 41, 48, 56, 61, 67, 73, 79, 85, 91, 97]
        curve_y = [15, 24, 43, 52, 40, 56, 72, 88, 96, 86, 76, 56, 40, 22, 12]
        eq_y = [14, 18, 25, 31, 34, 39, 46, 53, 57, 55, 50, 42, 33, 22, 15]
        fig_cycle = go.Figure()
        fig_cycle.add_trace(go.Scatter(x=curve_x, y=eq_y, mode="lines", line=dict(color="rgba(148,163,184,0.45)", width=2, dash="dash"), name="40W Equilibrium Anchor"))
        fig_cycle.add_trace(go.Scatter(x=curve_x, y=curve_y, mode="lines", line=dict(color="#38bdf8", width=3.5, shape="spline"), name="Market Price Perception"))
        st_x_pos = {1: 11, 2: 23, 3: 35, 4: 48, 5: 61, 6: 73, 7: 85, 8: 94}
        st_y_pos = {1: 24, 2: 43, 3: 40, 4: 72, 5: 96, 6: 76, 7: 40, 8: 16}
        for s_num, sm in STAGE_META.items():
            fig_cycle.add_annotation(x=st_x_pos[s_num], y=st_y_pos[s_num] + (7 if s_num != 3 else -8), text=f"<b>{sm['short']}</b>", showarrow=False, font=dict(size=11, color=sm["color"]))

        by_stage = {}
        for a in enriched_assets:
            by_stage.setdefault(a["stage"], []).append(a)
        px_x, px_y, px_txt, px_col, px_hover = [], [], [], [], []
        for s_num, group in by_stage.items():
            group_sorted = sorted(group, key=lambda item: -item["pct_vs_40w"])
            n_g = len(group_sorted)
            for j, a in enumerate(group_sorted):
                px_x.append(st_x_pos[s_num] + ((j - (n_g - 1) / 2.0) * 2.3 if n_g > 1 else 0.0))
                px_y.append(st_y_pos[s_num] + (((j % 3) - 1) * 4.8 if n_g > 2 else 0.0))
                px_txt.append(a["short"])
                px_col.append(a["stage_color"])
                px_hover.append(
                    f"<b>{a['name']}</b><br>Stage: {a['stage_name']}<br>"
                    f"Price: {a['fmt_price']} (TR {a['pct_vs_40w']:+.2f}% vs 40W)<br>"
                    f"Top 52W Corr: {a['emp_top_52w']}"
                )
        fig_cycle.add_trace(go.Scatter(x=px_x, y=px_y, mode="markers+text", text=px_txt, textposition="top center", marker=dict(size=14, color=px_col, line=dict(width=2, color="#0b0f19")), hovertext=px_hover, hoverinfo="text", name="V4 Sleeves"))
        fig_cycle.update_layout(height=390, margin=dict(l=15, r=15, t=15, b=15), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.45)", xaxis=dict(visible=False, range=[0, 102]), yaxis=dict(visible=False, range=[0, 112]), legend=dict(orientation="h", y=1.06, x=0))
        st.plotly_chart(fig_cycle, width="stretch")

        st.divider()
        c_sel1, c_sel2, c_sel3 = st.columns([1.8, 1.2, 1.0])
        asset_keys_ordered = [a["key"] for a in enriched_assets]
        asset_labels = {a["key"]: f"{a['name']} ({a['short']} · {a['stage_short']})" for a in enriched_assets}
        with c_sel1:
            insp_key = st.selectbox("Select V4 Sleeve to Inspect", options=asset_keys_ordered, format_func=lambda k: asset_labels[k], index=0)
        with c_sel2:
            lookback_choice = st.selectbox("Chart Horizon", ["3 Years", "5 Years", "10 Years", "20 Years", "Max Full History"], index=2)
        with c_sel3:
            log_scale = st.toggle("Log Price Scale", value=True)

        a_meta = next(a for a in enriched_assets if a["key"] == insp_key)
        f_insp = bundle["frames"][insp_key].dropna(subset=["px_close", "px_ma_slow"]).copy()
        lb_map = {"3 Years": 156, "5 Years": 261, "10 Years": 522, "20 Years": 1044, "Max Full History": len(f_insp)}
        f_sub = f_insp.tail(lb_map[lookback_choice])

        fig_insp = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.68, 0.32],
            subplot_titles=(f"{a_meta['name']} — Weekly Price vs. 10W, 40W, 104W & 200W Anchors", "Layer 2 Reflexive Conviction Score"),
        )
        fig_insp.add_trace(go.Scatter(x=f_sub.index, y=f_sub["px_close"], name="Weekly Price", line=dict(color="#f8fafc", width=2.2)), row=1, col=1)
        fig_insp.add_trace(go.Scatter(x=f_sub.index, y=f_sub["px_ma_fast"], name="10W Fast MA", line=dict(color="#38bdf8", width=1.3, dash="dot")), row=1, col=1)
        fig_insp.add_trace(go.Scatter(x=f_sub.index, y=f_sub["px_ma_slow"], name="40W Equilibrium Gate", line=dict(color="#f59e0b", width=2.0)), row=1, col=1)
        fig_insp.add_trace(go.Scatter(x=f_sub.index, y=f_sub["px_ma_104w"], name="104W (2Y) MA", line=dict(color="#a78bfa", width=1.6, dash="dash")), row=1, col=1)
        if "px_ma_200w" in f_sub.columns:
            fig_insp.add_trace(go.Scatter(x=f_sub.index, y=f_sub["px_ma_200w"], name="200W (4Y) Secular MA", line=dict(color="#34d399", width=1.8, dash="longdash")), row=1, col=1)

        l2_colors = ["#34d399" if v >= 15 else ("#f87171" if v <= -15 else "#94a3b8") for v in f_sub["l2_score"]]
        fig_insp.add_trace(go.Bar(x=f_sub.index, y=f_sub["l2_score"], name="L2 Score", marker_color=l2_colors), row=2, col=1)
        fig_insp.update_yaxes(type="log" if log_scale else "linear", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_insp.update_yaxes(range=[-100, 100], gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_insp.update_layout(height=500, margin=dict(l=15, r=15, t=40, b=15), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig_insp, width="stretch")

        insp_f_rows = []
        for fk, flbl, b_u in [
            ("d_real10_bps", "Δ10Y TIPS Real Yield", "per +10bp"),
            ("d_be10_bps", "Δ10Y Breakeven Inflation", "per +10bp"),
            ("d_y10_bps", "Δ10Y Nominal Yield", "per +10bp"),
            ("d_2s10s_bps", "Δ2s10s Curve Slope", "per +10bp"),
            ("d_2y_effr_bps", "Δ(2Y − EFFR) Policy Spread", "per +10bp"),
            ("d_dxy_pct", "ΔDXY (US Dollar Index)", "per +1% DXY"),
            ("d_credit_pct", "ΔCredit Ratio (HY / UST)", "per +1% HY/UST"),
            ("d_netliq_pct", "ΔNet Fed USD Liquidity", "per +1% NetLiq"),
            ("ret_voo_pct", "VOO (S&P 500) Weekly Return", "β vs VOO"),
            ("ret_tlt_pct", "TLT (20Y+ UST) Weekly Return", "β vs TLT"),
        ]:
            c13_v, c52_v, c104_v, b52_v = a_meta["corr_13w"][fk], a_meta["corr_52w"][fk], a_meta["corr_104w"][fk], a_meta["beta_52w"][fk]
            insp_f_rows.append({
                "Macro / Cross-Asset Factor": flbl,
                "104W Corr (2Y)": c104_v,
                "52W Corr (1Y)": c52_v,
                "13W Corr (1Q)": c13_v,
                "13W − 52W Shift": round(c13_v - c52_v, 2),
                "52W OLS Sensitivity (Beta)": f"{b52_v:+.2f}% {b_u}",
            })
        st.dataframe(pd.DataFrame(insp_f_rows), width="stretch", hide_index=True)

    # ==================== TAB 8: NEWS DIVERGENCE & DAILY SOROS MEMO ====================
    with tabs[7]:
        st.markdown("#### 📰 V4 Layer 3 · Cross-Market Ratios & News-vs.-Price Divergence")
        plumb = l3.get("plumbing", {})
        sc_p, od_p, mw_p = plumb.get("shadow_credit", {}), plumb.get("oil_divergence", {}), plumb.get("mstr_wrapper", {})
        p_c1, p_c2, p_c3 = st.columns(3)
        p_c1.metric("Private Credit Ratio (BIZD vs IEF)", f"${sc_p.get('bizd_px', 0) or 0:.2f}", f"{sc_p.get('ratio_vs_50d_pct', 0):+.2f}% vs 50D · {sc_p.get('status', 'N/A')}")
        p_c2.metric("Spot Crude vs Broad Commodities (WTI vs DBC)", f"${od_p.get('wti_px', 0) or 0:.2f}/bbl", f"WTI 20D {od_p.get('wti_20d_pct', 0):+.1f}% vs DBC {od_p.get('xle_20d_pct', 0):+.1f}%")
        p_c3.metric("Levered Equity Proxy vs Spot (MSTR vs BTC)", f"${mw_p.get('mstr_px', 0) or 0:.2f}", f"MSTR/BTC {mw_p.get('ratio_vs_50d_pct', 0):+.1f}% vs 50D · 5D {mw_p.get('mstr_5d_pct', 0):+.1f}%")

        if asset_news:
            c_scat, c_tbl = st.columns([1.2, 1.4])
            with c_scat:
                fig_div = go.Figure()
                fig_div.add_hline(y=0, line_dash="dot", line_color="rgba(148,163,184,0.4)")
                fig_div.add_vline(x=0, line_dash="dot", line_color="rgba(148,163,184,0.4)")
                xs = [asset_news[a["key"]]["sentiment"] for a in enriched_assets]
                ys = [asset_news[a["key"]]["ret_5d"] for a in enriched_assets]
                cols = [asset_news[a["key"]]["color"] for a in enriched_assets]
                txts = [a["short"] for a in enriched_assets]
                fig_div.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=txts, textposition="top center", marker=dict(size=13, color=cols, line=dict(width=1.5, color="#0b0f19"))))
                fig_div.update_layout(height=360, margin=dict(l=10, r=10, t=15, b=15), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.42)", xaxis=dict(title="Blended News Sentiment (-1 to +1)", range=[-0.75, 0.75]), yaxis=dict(title="5-Day Price Return (%)", ticksuffix="%"), showlegend=False)
                st.plotly_chart(fig_div, width="stretch")
            with c_tbl:
                div_df = pd.DataFrame([{
                    "Sleeve": a["short"], "ETF": a["etf"], "Stage": a["stage_short"],
                    "News Sent": asset_news[a["key"]]["sentiment"], "5D Px %": asset_news[a["key"]]["ret_5d"],
                    "20D Px %": asset_news[a["key"]]["ret_20d"], "Signal": asset_news[a["key"]]["badge"],
                    "Latest Headline": asset_news[a["key"]]["top_headline"],
                } for a in enriched_assets])
                st.dataframe(div_df, width="stretch", hide_index=True, height=360)

        memo_history = load_memo_history()
        latest_memo = load_latest_memo()
        if latest_memo or memo_history:
            st.divider()
            st.markdown("#### 🎩 Saved George Soros Post-Close CIO Memo Archive")
            hist = memo_history if memo_history else [latest_memo]
            sel_m = st.selectbox(
                "Select Saved Memo",
                options=list(range(len(hist))),
                format_func=lambda i: f"{hist[i].get('market_date', 'N/A')} · [{hist[i].get('stance_verdict', 'MEMO')}] {hist[i].get('headline', '')[:75]}",
            )
            with st.container(border=True):
                st.markdown(hist[sel_m].get("memo_markdown", hist[sel_m].get("memo_raw", "")))

    # ==================== TAB 9: 64-YR WALK-FORWARD AUDIT ====================
    with tabs[8]:
        st.markdown(f"#### 🛡️ Strict Zero-Hindsight 64-Year Walk-Forward Audit (`{bundle['universe_label']}`)")
        st.caption(
            "Every rule tested with **strict Friday EOD signal → next-Monday execution lag**, **15–30 bps turnover friction**, "
            "**`SGOV` 3M T-Bill cash sweep**, and **zero hardcoded ticker factor signs in `Soros V4 Adaptive`**."
        )

        comp = bt["comparison"]
        era_blocks = [
            ("1. Pre-2000 Discovery (1962–1999 · incl. 1970s Stagflation)", "pre_1962_1999"),
            ("2. Blind 27-Yr Out-of-Sample (2000–2026 · Dot-Com, GFC, 2022, TIPS)", "oos_2000_now"),
            ("3. Modern All-Sleeve Era incl. BTC On-Chain (2011–2026)", "modern_2011_now"),
            ("4. Full 64-Year Multi-Cycle History (1962–2026)", "full_1962_now"),
        ]
        comp_rows = []
        for w_lbl, w_key in era_blocks:
            for m_k, m_name in [
                ("bh_mn",       "Macro-Neutral Buy & Hold"),
                ("v2_spine_mn", "Macro-Neutral · V2 Nominal Spine (40W Gate + Nominal L2)"),
                ("v4_adapt_mn", "Macro-Neutral · Soros V4 Adaptive (104W Empirical Corr + MVRV<1 Trench)"),
                ("v2_spine_ew", "Equal-Weight 1/N · V2 Nominal Spine (Zero Handpicked Weights)"),
                ("v4_adapt_ew", "Equal-Weight 1/N · Soros V4 Adaptive (Zero Weights + Zero Hardcoded Signs)"),
            ]:
                st_m = comp[w_key][m_k]
                comp_rows.append({
                    "Test Era": w_lbl,
                    "Portfolio Model": m_name,
                    "Years": st_m["years"],
                    "CAGR %": st_m["cagr_pct"],
                    "Ann. Vol %": st_m["vol_pct"],
                    "Max Drawdown %": st_m["max_dd_pct"],
                    "Sharpe": st_m["sharpe"],
                    "Sortino": st_m["sortino"],
                    "Calmar": st_m["calmar"],
                    "Avg Invested %": st_m["avg_invested_pct"],
                })
        st.dataframe(
            pd.DataFrame(comp_rows),
            width="stretch", hide_index=True, height=450,
            column_config={
                "CAGR %": st.column_config.NumberColumn(format="%.2f%%"),
                "Ann. Vol %": st.column_config.NumberColumn(format="%.2f%%"),
                "Max Drawdown %": st.column_config.NumberColumn(format="%.2f%%"),
                "Avg Invested %": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        st.divider()
        st.markdown("#### Cumulative Equity & Drawdown Curves (`Buy & Hold` vs. `V2 Spine` vs. `Soros V4 Adaptive`)")
        h_choice = st.radio(
            "Select Backtest Window",
            options=[
                ("oos_2000_now", "Blind 27-Year Out-of-Sample (2000–Present)"),
                ("modern_2011_now", "Modern All-Sleeve Era incl. BTC On-Chain (2011–Present)"),
                ("pre_1962_1999", "Pre-2000 Discovery incl. 1970s Stagflation (1962–1999)"),
                ("full_1962_now", "Full 64-Year Multi-Cycle History (1962–Present)"),
            ],
            format_func=lambda x: x[1],
            horizontal=True,
        )
        d0_map = {"modern_2011_now": "2011-05-01", "oos_2000_now": "2000-01-01", "pre_1962_1999": "1962-10-05", "full_1962_now": "1962-10-05"}
        d0 = d0_map[h_choice[0]]
        d1 = "1999-12-31" if h_choice[0] == "pre_1962_1999" else "2099-12-31"

        def eq_and_dd(rs: pd.Series):
            rs = rs[(rs.index >= d0) & (rs.index <= d1)]
            eq = np.exp(np.log1p(rs.clip(lower=-0.99)).cumsum()) * 100.0
            dd = (eq / eq.cummax() - 1.0) * 100.0
            return eq, dd

        eq_bh, dd_bh = eq_and_dd(bt["returns_bh_mn"])
        eq_v2, dd_v2 = eq_and_dd(bt["returns_v2_mn"])
        eq_v4, dd_v4 = eq_and_dd(bt["returns_v4_mn"])

        fig_bt = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.64, 0.36],
            subplot_titles=("Cumulative Growth of $100 (Log Scale, Net of Friction)", "Underwater Drawdown (%)"),
        )
        fig_bt.add_trace(go.Scatter(x=eq_bh.index, y=eq_bh, name="Macro-Neutral Buy & Hold", line=dict(color="#94a3b8", width=1.6, dash="dot")), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq_v2.index, y=eq_v2, name="V2 Nominal Spine", line=dict(color="#38bdf8", width=2.0)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=eq_v4.index, y=eq_v4, name="Soros V4 Adaptive (Zero Hardcoded Signs)", line=dict(color="#34d399", width=2.6)), row=1, col=1)
        fig_bt.add_trace(go.Scatter(x=dd_bh.index, y=dd_bh, name="B&H Drawdown", line=dict(color="#f87171", width=1.3), fill="tozeroy", fillcolor="rgba(248,113,113,0.12)"), row=2, col=1)
        fig_bt.add_trace(go.Scatter(x=dd_v2.index, y=dd_v2, name="V2 Spine Drawdown", line=dict(color="#38bdf8", width=1.4, dash="dot")), row=2, col=1)
        fig_bt.add_trace(go.Scatter(x=dd_v4.index, y=dd_v4, name="Soros V4 Adaptive Drawdown", line=dict(color="#34d399", width=1.9)), row=2, col=1)
        fig_bt.update_yaxes(type="log", gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
        fig_bt.update_yaxes(ticksuffix="%", gridcolor="rgba(148,163,184,0.12)", row=2, col=1)
        fig_bt.update_layout(height=510, margin=dict(l=15, r=15, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(19,27,46,0.38)", legend=dict(orientation="h", y=1.08, x=0))
        st.plotly_chart(fig_bt, width="stretch")


if auto_stream:
    @st.fragment(run_every="15m")
    def _auto_v4():
        render_v4_dashboard()
    _auto_v4()
else:
    render_v4_dashboard()
