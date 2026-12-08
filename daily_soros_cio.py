"""
Daily George Soros Reflexive CIO Briefing Generator (`daily_soros_cio.py`).

Runs automatically every Weekday at 1:15 PM PT (4:15 PM ET US Market Post-Close) via GitHub Actions,
or on-demand inside Streamlit (`app.py`):
1. Syncs live 14-asset Layer 1 (40W/10W/200W) + Layer 2 (FCI, VaR, 104W Stretch, CoinMetrics BTC MVRV) state.
2. Pulls Layer 3 StockData.org entity sentiment + Yahoo Finance news + 3 cross-market blind-spot monitors
   (`BIZD/IEF` Private Credit, `WTI vs XLE` Physical Crude, `MSTR/BTC` Corporate Wrapper).
3. Pulls broad off-chart macro & policy RSS wires (Federal Reserve, CNBC Economy & World, MarketWatch).
4. Compares today's state against the prior saved memo (`data_memos/latest_memo.json`) for day-over-day
   memory, stage-flip detection, and Sorosian fallibility self-critique.
5. Calls Gemini API (`GEMINI_API_KEY`) with live Google Search grounding enabled to author a first-person
   George Soros post-close CIO memo, saving to `data_memos/latest_memo.json` and `data_memos/memo_history.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import socket
import xml.etree.ElementTree as ET

import requests

from soros_engine import run_full_soros_pipeline
from soros_news_layer3 import fetch_layer3_soros_intelligence
from soros_option_scanner import scan_triple_lock_options

BASE_DIR = Path(__file__).resolve().parent
MEMO_DIR = BASE_DIR / "data_memos"
LATEST_MEMO_PATH = MEMO_DIR / "latest_memo.json"
HISTORY_MEMO_PATH = MEMO_DIR / "memo_history.json"
MAX_HISTORY_ENTRIES = 60

MACRO_RSS_FEEDS = [
    ("Fed Policy", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("CNBC Macro", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=20910258"),
    ("CNBC World", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100727362"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
]

GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]


def _network_available() -> bool:
    try:
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)
        return True
    except OSError:
        return False


def get_secret(key_name: str) -> str:
    """Resolve secret from environment, Streamlit runtime secrets, or local .streamlit/secrets.toml."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key_name in st.secrets:
            return str(st.secrets[key_name]).strip()
    except Exception:
        pass
    secrets_path = BASE_DIR / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        try:
            txt = secrets_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(rf'^{re.escape(key_name)}\s*=\s*["\']([^"\']+)["\']', txt, re.M)
            if m:
                return m.group(1).strip()
        except Exception:
            pass
    return ""


def fetch_macro_rss_headlines(max_items: int = 18) -> list[dict]:
    """Fetch broad off-chart macro, central-bank, and geopolitical RSS headlines."""
    if not _network_available():
        return []
    items: list[dict] = []
    seen: set[str] = set()
    headers = {"User-Agent": "Mozilla/5.0 (SorosReflexivityCIO/1.0)"}

    for source_label, url in MACRO_RSS_FEEDS:
        try:
            resp = requests.get(url, headers=headers, timeout=6)
            if resp.status_code != 200 or not resp.text:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:6]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if not title or title.lower() in seen:
                    continue
                seen.add(title.lower())
                items.append({"source": source_label, "title": title, "url": link, "published": pub[:25]})
        except Exception:
            continue
    return items[:max_items]


def load_latest_memo() -> dict | None:
    if not LATEST_MEMO_PATH.exists():
        return None
    try:
        return json.loads(LATEST_MEMO_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_memo_history() -> list[dict]:
    if not HISTORY_MEMO_PATH.exists():
        latest = load_latest_memo()
        return [latest] if latest else []
    try:
        data = json.loads(HISTORY_MEMO_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def compute_day_over_day_diff(live_assets: list[dict], macro: dict, cash_pct: float, prior: dict | None) -> list[str]:
    """Compare today's post-close snapshot with the prior saved memo snapshot."""
    if not prior or not prior.get("asset_snapshot"):
        return ["Initial baseline snapshot recorded (no prior memo on file yet)."]

    prev_map = {a["key"]: a for a in prior.get("asset_snapshot", []) if "key" in a}
    prev_cash = prior.get("cash_target_pct")
    diffs: list[str] = []

    if prev_cash is not None and abs(cash_pct - float(prev_cash)) >= 0.15:
        diffs.append(
            f"Portfolio T-Bill Cash Reserve shifted from {float(prev_cash):.2f}% -> {cash_pct:.2f}% "
            f"(vs prior memo on {prior.get('market_date', 'prior run')})."
        )

    prev_macro = prior.get("macro_snapshot", {})
    if prev_macro:
        if "ust10y" in prev_macro and abs(macro["ust10y"] - float(prev_macro["ust10y"])) >= 0.04:
            diffs.append(f"US 10Y Yield moved {float(prev_macro['ust10y']):.2f}% -> {macro['ust10y']:.2f}%.")
        if "vix" in prev_macro and abs(macro["vix"] - float(prev_macro["vix"])) >= 1.0:
            diffs.append(f"VIX moved {float(prev_macro['vix']):.2f} -> {macro['vix']:.2f}.")

    for a in live_assets:
        p = prev_map.get(a["key"])
        if not p:
            continue
        if p.get("l1_gate") != a["l1_gate"]:
            direction = "ENTERED ACTIVE TREND (Gate 0 -> 1)" if a["l1_gate"] == 1 else "EXITED TO T-BILLS (Gate 1 -> 0)"
            diffs.append(f"GATE FLIP — {a['short']} ({a['etf']}): {direction} at {a['fmt_price']} ({a['stage_short']}).")
        elif p.get("stage_short") != a["stage_short"]:
            diffs.append(f"STAGE SHIFT — {a['short']}: {p.get('stage_short')} -> {a['stage_short']} ({a['fmt_price']}).")
        elif abs(a["target_wt_pct"] - float(p.get("target_wt_pct", 0.0))) >= 0.25:
            diffs.append(
                f"SIZE ADJUSTMENT — {a['short']}: {float(p.get('target_wt_pct', 0.0)):.2f}% -> {a['target_wt_pct']:.2f}% "
                f"(L2 Dial {a['l2_mult']:.2f}x)."
            )

    if not diffs:
        diffs.append(
            f"No binary 40W gate flips or stage transitions since {prior.get('market_date', 'prior close')}; "
            f"macro regime remains {cash_pct:.2f}% in 3M T-Bills."
        )
    return diffs[:8]


def _escape_streamlit_dollars(md_text: str) -> str:
    """Prevent Streamlit/KaTeX from treating two dollar amounts in prose as math, without touching `code` spans."""
    parts = re.split(r"(`[^`]*`)", md_text)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", parts[i])
    return "".join(parts)


def _build_soros_prompt(
    macro: dict,
    cash_pct: float,
    risk_pct: float,
    live_assets: list[dict],
    l3: dict,
    rss_headlines: list[dict],
    dod_diffs: list[str],
    prior_memo: dict | None,
    opt_scan: dict | None = None,
) -> tuple[str, str]:
    as_of = macro["as_of"]
    try:
        weekday_name = dt.date.fromisoformat(as_of).strftime("%A")
    except Exception:
        weekday_name = dt.datetime.now(dt.timezone.utc).strftime("%A")
    is_friday = weekday_name == "Friday"

    system_instruction = (
        "You are George Soros writing your daily post-close Chief Investment Officer (CIO) Reflexivity Memo "
        "grounded in 'The Alchemy of Finance' (cognitive function y = f(x), manipulative function x = phi(y), "
        "fallibility, fertile fallacies, collateral/credit reflexivity, and asymmetric survival-first sizing).\n\n"
        "RULES:\n"
        "1. Speak in first person ('I') with George Soros's sharp, unsentimental, institutional macro voice—never generic AI filler.\n"
        "2. Ground every claim in the exact live numbers, stages, z-scores, cross-market plumbing monitors (BIZD, WTI vs XLE, MSTR vs BTC, CoinMetrics MVRV), and breaking news headlines provided (plus live Google Search if enabled for today's macro catalysts).\n"
        "3. Explicitly state whether TODAY is Friday (official weekly Layer 1 40W/10W gate lock) or Mon–Thu (intra-week tape where weekly gates wait for Friday 4:00 PM ET confirmation).\n"
        "4. Audit your prior memo's thesis against today's tape (Sorosian fallibility: admit immediately if price vs. news falsifies or strengthens yesterday's view).\n"
        "5. Output ONLY valid Markdown following the exact format requested. Start Line 1 with 'HEADLINE: <crisp 8-14 word macro title>' and Line 2 with 'VERDICT: <one of: AGREE — DEFENSIVE FORTRESS | AGREE WITH TACTICAL CAUTION | INFLECTION WATCH | OVERRIDE WARNING>' followed by a blank line and the 5 Markdown sections."
    )

    asset_lines = []
    asset_news = l3.get("asset_news", {})
    for a in live_assets:
        an = asset_news.get(a["key"], {})
        gate_str = f"IN ({a['target_wt_pct']:.2f}%)" if a["l1_gate"] == 1 else "CASH (0.00%)"
        alert_str = f" | IntraWeek: {a['intraweek_alert']}" if a.get("intraweek_alert") else ""
        asset_lines.append(
            f"- {a['short']} ({a['etf']}): Px {a['fmt_price']} | 40W {a['fmt_ma40']} ({a['pct_vs_40w']:+.2f}%) | "
            f"200W 4Y ({a['pct_vs_200w']:+.1f}%) | Stage: {a['stage_short']} | Gate: {gate_str} | "
            f"L2 Score {a['l2_score']:+.1f} ({a['l2_mult']:.2f}x) | "
            f"L3 NewsSent {an.get('sentiment', 0.0):+.2f} [{an.get('badge', 'N/A')}] | "
            f"5D {an.get('ret_5d', 0.0):+.1f}%, 20D {an.get('ret_20d', 0.0):+.1f}% | "
            f"TopHeadline: \"{an.get('top_headline', 'None')[:95]}\"{alert_str}"
        )

    plumbing = l3.get("plumbing", {})
    plumbing_lines = []
    sc = plumbing.get("shadow_credit", {})
    if sc.get("bizd_px") is not None:
        plumbing_lines.append(
            f"- Private Credit / Shadow AI Debt (BIZD vs IEF): BIZD ${sc['bizd_px']:.2f}, "
            f"BIZD/IEF vs 50D MA {sc.get('ratio_vs_50d_pct', 0.0):+.2f}%, "
            f"5D {sc.get('bizd_5d_pct', 0.0):+.1f}%, 20D {sc.get('bizd_20d_pct', 0.0):+.1f}% -> {sc.get('status', 'N/A')}"
        )
    od = plumbing.get("oil_divergence", {})
    if od.get("wti_px") is not None:
        plumbing_lines.append(
            f"- Physical WTI Crude (CL=F) vs Energy Equities (XLE): WTI ${od['wti_px']:.2f} "
            f"(5D {od.get('wti_5d_pct', 0.0):+.1f}%, 20D {od.get('wti_20d_pct', 0.0):+.1f}%) vs "
            f"XLE (5D {od.get('xle_5d_pct', 0.0):+.1f}%, 20D {od.get('xle_20d_pct', 0.0):+.1f}%) -> {od.get('status', 'N/A')}"
        )
    mw = plumbing.get("mstr_wrapper", {})
    if mw.get("mstr_px") is not None:
        plumbing_lines.append(
            f"- BTC Corporate-Treasury Wrapper (MSTR vs BTC): MSTR ${mw['mstr_px']:.2f} "
            f"(5D {mw.get('mstr_5d_pct', 0.0):+.1f}%, 20D {mw.get('mstr_20d_pct', 0.0):+.1f}%), "
            f"MSTR/BTC vs 50D MA {mw.get('ratio_vs_50d_pct', 0.0):+.1f}% -> {mw.get('status', 'N/A')}"
        )

    wire_lines = [
        f"- [{h.get('source', 'Wire')}] ({h.get('symbols', '')}) Sent={h.get('sentiment', 0.0):+.2f}: {h.get('title', '')}"
        for h in l3.get("headline_stream", [])[:14]
    ]
    rss_lines = [f"- [{r['source']}] {r['title']}" for r in rss_headlines[:15]]

    opt_lines = []
    if opt_scan and opt_scan.get("setups"):
        opt_lines.append(
            f"Engine: {opt_scan.get('engine_version', 'V2 Anti-Hindsight')} | "
            f"T-Bill Interest Convexity Budget ($100k Ref): ${opt_scan['annual_tbill_yield_usd']:,.0f}/yr "
            f"| Max Risk Per Trade: ${opt_scan['per_trade_risk_cap_usd']:,.0f} (0.50%) "
            f"| 3/3 Active: {opt_scan['actionable_count']} | 2/3 Stalking/Coiled: {opt_scan['stalking_count']}"
        )
        opt_lines.append(
            "Anti-Hindsight Rule: 100% Defined-Risk 75-DTE ATM-Anchored Bull Call Debit Spreads (~2.0x–3.2x max gain) "
            "on 10 Growth/Real-Commodity/Crypto sleeves ONLY (Bonds/FX & Top-Picking Bear Puts excluded per 1928-2026 OOS audit)."
        )
        for s in opt_scan["setups"][:6]:
            sp = s["spread"]
            opt_lines.append(
                f"- {s['opt_tkr']} ({s['short']}) [{s['status_badge']} · {s.get('playbook', 'Playbook A')}]: "
                f"Spot ${s['spot']:.2f} vs 40W ${s['ma40_etf']:.2f} | "
                f"{sp['ticket_str']} @ Est Debit ${sp['debit']:.2f} -> {sp['payout_mult']:.2f}x Max Gain "
                f"(Risk ${s['total_risk_usd']:,.0f} -> MaxVal ${s['total_max_value_usd']:,.0f}) | "
                f"Stop: {s.get('stop_rule_str', 'N/A')} | "
                f"Lock1: {s['lock1_label']} | Lock2: {s['lock2_label']} | Trigger: {s['trigger_needed']}"
            )

    prior_section = "None (this is the inaugural saved memo)."
    if prior_memo:
        prior_section = (
            f"Prior Memo Date: {prior_memo.get('market_date')} | Verdict: {prior_memo.get('stance_verdict')}\n"
            f"Prior Headline: {prior_memo.get('headline')}\n"
            f"Prior Memo Excerpt:\n{prior_memo.get('memo_raw', '')[:900]}"
        )

    user_prompt = f"""TODAY'S POST-CLOSE DOSSIER ({weekday_name}, {as_of} · {'FRIDAY WEEKLY GATE LOCK' if is_friday else 'INTRA-WEEK CLOSE'}):

1. SYSTEM PORTFOLIO ALLOCATION (Macro-Neutral Structural Base, Zero Hindsight):
- Recommended Cash / 3M US T-Bills (SGOV / BIL @ {macro['tbill']:.2f}%): {cash_pct:.2f}%
- Recommended Active Risk Sleeve Weight: {risk_pct:.2f}% ({macro['breadth_bull_cnt']} of {macro['breadth_total']} sleeves above 40W gate)
- US 10Y Yield: {macro['ust10y']:.2f}% (52W easing z = {macro['rate_z']:+.2f}σ; negative = yields tighter than 1Y norm)
- US Dollar Index (DXY): {macro['dxy']:.2f} (52W liquidity z = {macro['dxy_z']:+.2f}σ)
- High-Yield Credit Spread Proxy (HYG/IEF): 52W z = {macro['credit_z']:+.2f}σ
- Volatility & Margin De-Grossing: VIX = {macro['vix']:.2f} (z = {macro['vix_z']:+.2f}σ) | MOVE Bond Vol = {macro['move']:.1f} (z = {macro['move_z']:+.2f}σ)
- Aggregate Risk FCI Impulse: {macro['fci_risk']:+.1f} / 100 | 10Y-3M Yield Curve Slope: {macro['yc_10y_3m']:+.2f}% | Credit State: {macro['credit_state']}
- Bitcoin On-Chain (CoinMetrics v4 as of {macro['cm_as_of']}): Live MVRV = {macro['btc_mvrv']:.2f}x | Network Realized Price = ${macro['btc_realized_px']:,.0f} | 4Y Rolling MVRV z = {macro['btc_mvrv_z4y']:+.2f}σ

2. DAY-OVER-DAY DELTAS VS. PRIOR MEMO:
{chr(10).join('- ' + d for d in dod_diffs)}

3. PRIOR SOROS MEMO (FOR CONTINUITY & FALLIBILITY SELF-AUDIT):
{prior_section}

4. CROSS-MARKET SHADOW PLUMBING & BLIND-SPOT MONITORS:
{chr(10).join(plumbing_lines) if plumbing_lines else '- Cross-market monitors unavailable.'}

5. ALL 14 STANDARD GLOBAL MACRO ASSETS (LAYER 1 + LAYER 2 + LAYER 3):
{chr(10).join(asset_lines)}

6. ENTITY-SCORED MARKET HEADLINES (STOCKDATA.ORG + YAHOO FINANCE):
{chr(10).join(wire_lines) if wire_lines else '- No entity headlines fetched.'}

7. BROAD MACRO, CENTRAL BANK & GEOPOLITICAL RSS WIRES:
{chr(10).join(rss_lines) if rss_lines else '- No RSS headlines fetched.'}

8. V2 ANTI-HINDSIGHT TRIPLE-LOCK OPTION SPREAD SCANNER (ATM-ANCHORED 75-DTE CALL SPREADS + VIRGIN SUPPORT + 2D VOL STOP):
{chr(10).join(opt_lines) if opt_lines else '- No option scan available.'}

---
Write today's concise, high-signal George Soros Post-Close Briefing (~500–750 words) using this exact format:
HEADLINE: <8-14 word institutional title>
VERDICT: <AGREE — DEFENSIVE FORTRESS | AGREE WITH TACTICAL CAUTION | INFLECTION WATCH | OVERRIDE WARNING>

### 1. Tape Audit & Fallibility Check ({weekday_name} Close)
(What changed today vs. yesterday's thesis, whether Friday weekly gates locked or remain intra-week previews, and what price action vs. headlines just proved or falsified.)

### 2. Reflexive Macro Loops & Off-Chart Plumbing
(Diagnose the live two-way feedback between rates/DXY/tariffs/central banks and collateral values—specifically addressing BIZD private credit, WTI physical crude vs. XLE, MSTR vs. BTC on-chain MVRV, and why TLT/FXY are or aren't working as hedges.)

### 3. My Verdict on Today's {cash_pct:.1f}% Cash / {risk_pct:.1f}% Risk Allocation
(State clearly where I agree with the quant engine and any discretionary override or stop-loss discipline I would enforce as human CIO.)

### 4. Asymmetric Watchlist & Next Stage 1 / 4 Triggers
(Highlight the top 2–3 Bullish Surviving Tests or Stage 8 washout setups and their exact 40W weekly close reclaim levels.)

### 5. Triple-Lock Option Setup Alerts (V2 Anti-Hindsight T-Bill Yield Sleeve)
(Review today's 3/3 Active and top 2/3 Stalking/Coiled 75-DTE ATM-Anchored Bull Call Debit Spreads from Section 8 across Playbook A [Surviving Washout Bottoms] and Playbook B [Virgin Bull-Support Pullbacks]—highlighting exact ATM strikes, ~2x–3x payouts, 2-day vol-scaled invalidation stops, why Bonds/FX & top-picking puts are skipped in favor of Layer 1's 40W cash gate, and whether to execute T+1 or wait for the floor to hold.)
"""
    return system_instruction, user_prompt


def _call_gemini_soros(system_instruction: str, user_prompt: str, api_key: str) -> tuple[str, str, list[dict]]:
    """Call Gemini REST API with Google Search grounding (with graceful model/tool fallback)."""
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for use_search_tool in (True, False):
            payload: dict = {
                "system_instruction": {"parts": [{"text": system_instruction}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.35,
                    "maxOutputTokens": 8192,
                },
            }
            if use_search_tool:
                payload["tools"] = [{"google_search": {}}]

            try:
                resp = requests.post(
                    url,
                    params={"key": api_key},
                    json=payload,
                    timeout=55,
                )
                if resp.status_code != 200:
                    continue
                body = resp.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    continue
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                if len(text) < 120:
                    continue

                sources: list[dict] = []
                gm = candidates[0].get("groundingMetadata") or {}
                for chunk in gm.get("groundingChunks") or []:
                    web = chunk.get("web") or {}
                    uri = web.get("uri")
                    title = web.get("title") or uri
                    if uri and not any(s["url"] == uri for s in sources):
                        sources.append({"title": title, "url": uri})

                mode_label = f"{model} + Google Search Grounding" if (use_search_tool and sources) else model
                return text, mode_label, sources[:8]
            except Exception:
                continue

    raise RuntimeError("All Gemini API model attempts failed — check GEMINI_API_KEY validity or quota.")


def _call_openai_fallback(system_instruction: str, user_prompt: str, api_key: str) -> tuple[str, str, list[dict]]:
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": "gpt-4o",
            "temperature": 0.35,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=55,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    return text, "gpt-4o", []


def _parse_memo_header(raw_text: str, cash_pct: float) -> tuple[str, str, str]:
    headline = f"Survival First: Holding {cash_pct:.1f}% in T-Bills While Reflexive Divergences Resolve"
    verdict = "AGREE WITH TACTICAL CAUTION"
    lines = raw_text.strip().splitlines()
    body_lines = []
    for idx, line in enumerate(lines):
        clean = line.strip().strip("*")
        if idx < 5 and clean.upper().startswith("HEADLINE:"):
            headline = clean.split(":", 1)[1].strip().strip('"')
        elif idx < 6 and clean.upper().startswith("VERDICT:"):
            verdict = clean.split(":", 1)[1].strip().strip('"')
        else:
            body_lines.append(line)
    body_md = "\n".join(body_lines).strip()
    return headline, verdict, body_md


def _deterministic_soros_fallback(
    macro: dict,
    cash_pct: float,
    risk_pct: float,
    live_assets: list[dict],
    l3: dict,
    dod_diffs: list[str],
    opt_scan: dict | None = None,
) -> tuple[str, str, str]:
    """Deterministic Soros memo used when GEMINI_API_KEY is not yet configured."""
    active = [a for a in live_assets if a["target_wt_pct"] > 0]
    active_str = ", ".join(f"{a['short']} ({a['etf']} {a['target_wt_pct']:.2f}%)" for a in active) or "None (100% Cash)"
    tlt = next(a for a in live_assets if a["key"] == "TLT")
    btc = next(a for a in live_assets if a["key"] == "BTC")
    plumbing = l3.get("plumbing", {})
    crude_note = ""
    od = plumbing.get("oil_divergence", {})
    if od.get("wti_px") is not None:
        crude_note = (
            f"Physical WTI crude (`${od['wti_px']:.2f}`, 20D `{od.get('wti_20d_pct', 0.0):+.1f}%`) vs `XLE` "
            f"(20D `{od.get('xle_20d_pct', 0.0):+.1f}%`) — `{od.get('status', 'N/A')}`."
        )
    pc_note = ""
    sc = plumbing.get("shadow_credit", {})
    if sc.get("bizd_px") is not None:
        pc_note = (
            f"Private credit (`BIZD` `${sc['bizd_px']:.2f}`) sits `{sc.get('ratio_vs_50d_pct', 0.0):+.2f}%` "
            f"vs its 50D `IEF` ratio (`{sc.get('status', 'N/A')}`)."
        )

    surviving = [
        a["short"]
        for a in live_assets
        if "Surviving Test" in l3.get("asset_news", {}).get(a["key"], {}).get("badge", "")
    ]
    watch = sorted([a for a in live_assets if a["l1_gate"] == 0], key=lambda x: -x["pct_vs_40w"])[:3]
    watch_bullets = "\n".join(
        f"- **{w['short']} (`{w['etf']}`)**: Live `{w['fmt_price']}` vs `{w['fmt_ma40']}` 40W trigger (`{w['pct_vs_40w']:+.2f}%` away · {w['stage_short']})."
        for w in watch
    )

    headline = f"{cash_pct:.1f}% T-Bill Fortress Holds as Only {macro['breadth_bull_cnt']}/{macro['breadth_total']} Global Sleeves Hold Above 40W Gates"
    verdict = "AGREE WITH TACTICAL CAUTION"
    body = f"""### 1. Tape Audit & Fallibility Check ({macro['as_of']} Close)
- {dod_diffs[0]}
- Breadth remains narrow (`{macro['breadth_bull_cnt']} of {macro['breadth_total']}` macro sleeves above their 40W anchors), confirming a synchronized cross-asset de-grossing rather than an isolated sector dip.

### 2. Reflexive Macro Loops & Off-Chart Plumbing
- **Rates & Dollar Chokehold**: With the 10Y Treasury yield at `{macro['ust10y']:.2f}%` (52W easing z = `{macro['rate_z']:+.2f}σ`) and `DXY` at `{macro['dxy']:.2f}`, `TLT` (`{tlt['fmt_price']}` vs `{tlt['fmt_ma40']}` 40W MA) cannot act as a safe-haven offset—making zero-duration `4.22%` 3M T-Bills (`SGOV`) strictly superior to long bonds.
- **Shadow Plumbing Check**: {pc_note} {crude_note}
- **Bitcoin On-Chain Capitulation**: `BTC` (`{btc['fmt_price']}`) trades below its Network Realized Price (`${macro['btc_realized_px']:,.0f}`, live `MVRV` `{macro['btc_mvrv']:.2f}×`, 4Y z = `{macro['btc_mvrv_z4y']:+.2f}σ`), signaling deep `Stage 8` holder capitulation while its weekly trend gate remains `0%`.

### 3. My Verdict on Today's {cash_pct:.1f}% Cash / {risk_pct:.1f}% Risk Allocation
I agree with holding **`{cash_pct:.2f}%` in 3M US T-Bills** alongside **`{risk_pct:.2f}%` active exposure (`{active_str}`)**. Survival during tightening feedback loops creates the unencumbered dry powder needed to size `1.2×–1.45×` into the next genuine `Stage 1` recovery. Keep any late-stage `Stage 6` commodity exposure on a tight leash if physical spot fails to confirm equity resilience.

### 4. Asymmetric Watchlist & Next Stage 1 / 4 Triggers
{f"- **Bullish Surviving Tests (Price Holding Up Through Negative News)**: {', '.join(surviving)}." if surviving else ""}
{watch_bullets}

### 5. Triple-Lock Option Setup Alerts (V2 Anti-Hindsight T-Bill Yield Sleeve)
"""
    if opt_scan and opt_scan.get("setups"):
        opt_bullets = "\n".join(
            f"- **{s['opt_tkr']} (`{s['status_badge']}` · `{s.get('playbook', 'Playbook A')}`)**: `{s['spread']['ticket_str']}` @ Est. `${s['spread']['debit']:.2f}` "
            f"(`{s['spread']['payout_mult']:.2f}×` max gain; Risk `${s['total_risk_usd']:,.0f}` -> `${s['total_max_value_usd']:,.0f}` | Stop `< ${s.get('stop_price', 0):.2f}`). {s['trigger_needed']}"
            for s in opt_scan["setups"][:3]
        )
        body = body.rstrip() + "\n" + opt_bullets + "\n"
    return headline, verdict, body.strip()


def generate_and_save_daily_soros_memo(
    require_llm: bool = False,
    preloaded_pipeline: dict | None = None,
    preloaded_l3: dict | None = None,
    preloaded_options: dict | None = None,
) -> dict:
    """Generate today's George Soros CIO Memo and persist to data_memos/."""
    data = preloaded_pipeline or run_full_soros_pipeline(
        enable_live_fetch=True, base_scheme="macro_neutral", stage_lens="secular"
    )
    macro = data["macro"]
    live_assets = data["live_assets"]
    cash_pct = data["cash_target_pct"]
    risk_pct = data["active_risk_pct"]

    l3 = preloaded_l3 or fetch_layer3_soros_intelligence(live_assets, macro)
    opt_scan = preloaded_options or scan_triple_lock_options(live_assets, macro, l3, 100_000.0, cash_pct)
    rss_headlines = fetch_macro_rss_headlines()
    prior_memo = load_latest_memo()
    dod_diffs = compute_day_over_day_diff(live_assets, macro, cash_pct, prior_memo)

    gemini_key = get_secret("GEMINI_API_KEY") or get_secret("GOOGLE_API_KEY")
    openai_key = get_secret("OPENAI_API_KEY")

    grounding_sources: list[dict] = []
    if gemini_key and _network_available():
        sys_inst, usr_prompt = _build_soros_prompt(
            macro, cash_pct, risk_pct, live_assets, l3, rss_headlines, dod_diffs, prior_memo, opt_scan
        )
        raw_text, model_used, grounding_sources = _call_gemini_soros(sys_inst, usr_prompt, gemini_key)
        headline, verdict, body_raw = _parse_memo_header(raw_text, cash_pct)
    elif openai_key and _network_available():
        sys_inst, usr_prompt = _build_soros_prompt(
            macro, cash_pct, risk_pct, live_assets, l3, rss_headlines, dod_diffs, prior_memo, opt_scan
        )
        raw_text, model_used, grounding_sources = _call_openai_fallback(sys_inst, usr_prompt, openai_key)
        headline, verdict, body_raw = _parse_memo_header(raw_text, cash_pct)
    else:
        if require_llm:
            raise RuntimeError(
                "Missing GEMINI_API_KEY (or OPENAI_API_KEY). Add GEMINI_API_KEY to GitHub Actions Secrets "
                "and Streamlit Cloud Secrets to run scheduled LLM Soros memos."
            )
        headline, verdict, body_raw = _deterministic_soros_fallback(
            macro, cash_pct, risk_pct, live_assets, l3, dod_diffs, opt_scan
        )
        model_used = "Deterministic Soros Rule Engine (Add GEMINI_API_KEY for LLM + Search Grounding)"

    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    memo_record = {
        "generated_at_utc": now_utc,
        "market_date": macro["as_of"],
        "model_used": model_used,
        "headline": headline,
        "stance_verdict": verdict,
        "memo_raw": body_raw,
        "memo_markdown": _escape_streamlit_dollars(body_raw),
        "day_over_day_diffs": dod_diffs,
        "grounding_sources": grounding_sources,
        "rss_count": len(rss_headlines),
        "stockdata_active": bool(l3.get("stockdata_active")),
        "cash_target_pct": round(cash_pct, 2),
        "active_risk_pct": round(risk_pct, 2),
        "macro_snapshot": {
            "ust10y": round(macro["ust10y"], 3),
            "dxy": round(macro["dxy"], 2),
            "vix": round(macro["vix"], 2),
            "move": round(macro["move"], 1),
            "btc_mvrv": round(macro["btc_mvrv"], 3),
            "breadth_bull_cnt": macro["breadth_bull_cnt"],
        },
        "asset_snapshot": [
            {
                "key": a["key"],
                "short": a["short"],
                "etf": a["etf"],
                "fmt_price": a["fmt_price"],
                "stage_short": a["stage_short"],
                "l1_gate": a["l1_gate"],
                "l2_mult": round(a["l2_mult"], 2),
                "target_wt_pct": round(a["target_wt_pct"], 2),
            }
            for a in live_assets
        ],
    }

    MEMO_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_MEMO_PATH.write_text(json.dumps(memo_record, indent=2), encoding="utf-8")

    history = load_memo_history()
    # Replace existing entry for the same market_date or prepend new day
    history = [h for h in history if h.get("market_date") != macro["as_of"]]
    history.insert(0, memo_record)
    history = history[:MAX_HISTORY_ENTRIES]
    HISTORY_MEMO_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return memo_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Daily George Soros Reflexive CIO Memo")
    parser.add_argument(
        "--require-llm",
        action="store_true",
        help="Fail with non-zero exit code if GEMINI_API_KEY / OPENAI_API_KEY is missing.",
    )
    args = parser.parse_args()
    memo = generate_and_save_daily_soros_memo(require_llm=args.require_llm)
    print(f"[OK] Saved Soros Memo for {memo['market_date']} ({memo['model_used']})")
    print(f"Headline: {memo['headline']}")
    print(f"Verdict:  {memo['stance_verdict']}")


if __name__ == "__main__":
    main()
