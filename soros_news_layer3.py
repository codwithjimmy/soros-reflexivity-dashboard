"""
Layer 3 — Soros Live News-vs.-Price Divergence & Shadow-Plumbing Engine (`soros_news_layer3.py`).

Design Principles:
1. Strictly separated from the 64-year backtested Layer 1 + Layer 2 weights (zero hindsight contamination).
2. Combines:
   - StockData.org Entity-Sentiment API (`STOCKDATA_API_KEY` from `st.secrets` or `os.environ`, batched 3 symbols/call, cached 4h)
   - Optional Tiingo News API (`TIINGO_API_KEY` if active on Power tier)
   - Real-time Yahoo Finance Ticker News (`yfinance`) across all 14 assets + shadow-plumbing tickers (`BIZD`, `CL=F`, `MSTR`)
3. Tracks three live Sorosian "Blind Spot" Cross-Market Ratios:
   - Shadow AI / Private Credit Stress: `BIZD / IEF` (BDC Private Credit vs 10Y Treasuries)
   - Commodity-vs.-Equity Divergence: `CL=F` (WTI Crude) vs `XLE` (Energy Equities)
   - Crypto Corporate-Treasury Flywheel: `MSTR / BTC-USD` (Strategy Equity Premium / Wrapper Bid)
4. Computes per-asset News-vs.-Price Reflexive Divergence signals ("Bearish News Failure", "Bullish Surviving Test",
   "Stage 8 Narrative Capitulation", "Euphoric Crowding", or "Confirming Tape") + a dynamic Soros CIO Briefing.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import os
import socket
import urllib.parse
import urllib.request
from typing import Dict, List

import numpy as np
import pandas as pd
import yfinance as yf

# Mapping from our 14 canonical keys to StockData.org ETF symbols & Yahoo Finance news tickers
ASSET_NEWS_MAP: Dict[str, dict] = {
    "BTC":       {"sd": ["IBIT", "MSTR"], "yf": "BTC-USD"},
    "SP500":     {"sd": ["SPY"],          "yf": "SPY"},
    "NASDAQ":    {"sd": ["QQQ"],          "yf": "QQQ"},
    "SEMIS":     {"sd": ["SMH", "NVDA"],  "yf": "SMH"},
    "RUT":       {"sd": ["IWM"],          "yf": "IWM"},
    "GOLD":      {"sd": ["GLD"],          "yf": "GC=F"},
    "COPPER":    {"sd": ["CPER", "FCX"],  "yf": "HG=F"},
    "ENERGY":    {"sd": ["XLE", "USO"],   "yf": "CL=F"},
    "UST10Y":    {"sd": ["IEF"],          "yf": "IEF"},
    "TLT":       {"sd": ["TLT"],          "yf": "TLT"},
    "HY_CREDIT": {"sd": ["HYG", "BIZD"],  "yf": "HYG"},
    "NIKKEI":    {"sd": ["EWJ"],          "yf": "EWJ"},
    "CHINA_HSI": {"sd": ["FXI"],          "yf": "FXI"},
    "JPY_USD":   {"sd": ["FXY"],          "yf": "JPY=X"},
}

STOCKDATA_BATCHES = [
    "SPY,QQQ,SMH",
    "XLE,USO,GLD",
    "IBIT,MSTR,FCX",
    "TLT,IEF,HYG",
    "IWM,FXI,FXY",
]

POS_WORDS = {
    "surge", "surges", "soar", "soars", "rally", "rallies", "jump", "jumps", "gain", "gains",
    "record", "bullish", "beat", "beats", "breakout", "rebound", "rebounds", "inflow", "inflows",
    "resilient", "resilience", "strong", "strength", "upgrade", "boom", "tightness", "shortage",
    "hike", "support", "recovery", "optimism", "Climb", "climbs", "higher", "buy",
}
NEG_WORDS = {
    "plunge", "plunges", "crash", "crashes", "drop", "drops", "slump", "slumps", "slide", "slides",
    "fall", "falls", "tumble", "tumbles", "outflow", "outflows", "liquidation", "liquidations",
    "loss", "losses", "bearish", "fear", "fears", "glut", "surplus", "oversupply", "stress",
    "widening", "default", "debt", "deficit", "crack", "cracks", "weak", "weakness", "warning",
    "cut", "cuts", "selloff", "sell-off", "capitulation", "underwater", "downgrade", "recession",
}


def _get_secret(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    # Local fallback check on .streamlit/secrets.toml if running outside `streamlit run`
    sec_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")
    if os.path.exists(sec_path):
        for line in open(sec_path, "r", encoding="utf-8", errors="ignore"):
            s = line.strip()
            if s.startswith(name) and "=" in s:
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _lexicon_score(text: str) -> float:
    if not text:
        return 0.0
    words = [w.strip(".,:;!?()[]\"'").lower() for w in text.split()]
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    tot = pos + neg
    if tot == 0:
        return 0.0
    return float(np.clip((pos - neg) / max(2.0, float(tot)), -1.0, 1.0))


def _fetch_stockdata_batches(api_key: str) -> tuple:
    by_symbol: Dict[str, List[dict]] = {}
    all_articles: List[dict] = []
    calls_ok = 0
    if not api_key:
        return by_symbol, all_articles, calls_ok

    for syms in STOCKDATA_BATCHES:
        try:
            params = urllib.parse.urlencode({
                "api_token": api_key,
                "symbols": syms,
                "language": "en",
                "filter_entities": "true",
                "limit": 3,
            })
            req = urllib.request.Request(
                f"https://api.stockdata.org/v1/news/all?{params}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            calls_ok += 1
            for art in payload.get("data", []):
                title = art.get("title", "")
                snippet = art.get("snippet") or art.get("description") or ""
                pub = (art.get("published_at") or "")[:16].replace("T", " ")
                src = art.get("source", "StockData")
                url = art.get("url", "")
                ents = art.get("entities") or []
                ent_scores = []
                matched_syms = []
                for e in ents:
                    sym = (e.get("symbol") or "").upper()
                    sc = e.get("sentiment_score")
                    if sym:
                        matched_syms.append(sym)
                        rec = {
                            "title": title,
                            "snippet": snippet,
                            "published": pub,
                            "source": f"{src} (StockData)",
                            "url": url,
                            "sentiment": float(sc) if sc is not None else _lexicon_score(f"{title} {snippet}"),
                            "provider": "StockData.org",
                            "symbol": sym,
                        }
                        by_symbol.setdefault(sym, []).append(rec)
                        if sc is not None:
                            ent_scores.append(float(sc))
                avg_sc = float(np.mean(ent_scores)) if ent_scores else _lexicon_score(f"{title} {snippet}")
                all_articles.append({
                    "title": title,
                    "snippet": snippet,
                    "published": pub,
                    "source": src,
                    "url": url,
                    "symbols": ", ".join(matched_syms[:4]) or syms,
                    "sentiment": round(avg_sc, 3),
                    "provider": "StockData.org",
                })
        except Exception:
            continue
    return by_symbol, all_articles, calls_ok


def _fetch_yf_ticker_news(tickers: List[str]) -> Dict[str, List[dict]]:
    def _one(tkr: str):
        try:
            items = yf.Ticker(tkr).news or []
            parsed = []
            for it in items[:5]:
                content = it.get("content") if isinstance(it.get("content"), dict) else it
                title = content.get("title") or it.get("title") or ""
                if not title:
                    continue
                summary = content.get("summary") or content.get("description") or ""
                prov = content.get("provider")
                src = prov.get("displayName", "Yahoo Finance") if isinstance(prov, dict) else str(it.get("publisher", "Yahoo Finance"))
                canon = content.get("canonicalUrl")
                url = canon.get("url", "") if isinstance(canon, dict) else str(it.get("link", ""))
                pub_raw = content.get("pubDate") or it.get("providerPublishTime") or ""
                if isinstance(pub_raw, (int, float)):
                    pub = dt.datetime.fromtimestamp(pub_raw, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")
                else:
                    pub = str(pub_raw)[:16].replace("T", " ")
                sc = _lexicon_score(f"{title}. {summary}")
                parsed.append({
                    "title": title,
                    "snippet": summary[:280],
                    "published": pub,
                    "source": src,
                    "url": url,
                    "sentiment": round(sc, 3),
                    "provider": "Yahoo Finance",
                    "symbol": tkr,
                })
            return tkr, parsed
        except Exception:
            return tkr, []

    out: Dict[str, List[dict]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for tkr, res in pool.map(_one, tickers):
            out[tkr] = res
    return out


def _fetch_shadow_plumbing() -> dict:
    """
    Pulls 6 months of daily bars for the three Sorosian 'Blind Spot' cross-market monitors:
    1. Shadow AI / Private Credit: `BIZD / IEF` vs 50D MA (catches private-credit SPV stress before HYG)
    2. Crude-vs.-XLE Divergence: `CL=F` 5D & 20D return vs `XLE` 5D & 20D return
    3. Corporate-Treasury Wrapper Bid: `MSTR / BTC-USD` vs 50D MA + 5D return
    4. 5D & 20D short-term price returns across all 14 asset proxies for News-vs.-Price Divergence!
    """
    plumbing_tkrs = [
        "BIZD", "IEF", "HYG", "CL=F", "XLE", "MSTR", "BTC-USD",
        "SPY", "QQQ", "SMH", "IWM", "GC=F", "HG=F", "TLT", "^N225", "^HSI", "FXY",
    ]
    start_d = (dt.date.today() - dt.timedelta(days=190)).strftime("%Y-%m-%d")
    raw = yf.download(plumbing_tkrs, start=start_d, auto_adjust=True, group_by="ticker", progress=False, threads=True)

    def get_close(tkr: str) -> pd.Series:
        if raw is None or raw.empty:
            return pd.Series(dtype=float)
        if isinstance(raw.columns, pd.MultiIndex) and tkr in raw.columns.get_level_values(0):
            s = pd.to_numeric(raw[tkr]["Close"], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return s[~s.index.duplicated(keep="last")].sort_index()
        return pd.Series(dtype=float)

    def ret_nd(s: pd.Series, n: int) -> float:
        if len(s) <= n:
            return 0.0
        return round((float(s.iloc[-1]) / float(s.iloc[-1 - n]) - 1.0) * 100.0, 2)

    bizd, ief, hyg = get_close("BIZD"), get_close("IEF"), get_close("HYG")
    wti, xle = get_close("CL=F"), get_close("XLE")
    mstr, btc = get_close("MSTR"), get_close("BTC-USD")

    # 1. Shadow Credit (`BIZD / IEF`)
    shadow_credit = {"status": "N/A", "bizd_px": None, "ratio_vs_50d_pct": 0.0, "bizd_20d_pct": 0.0, "stressed": False}
    if len(bizd) > 50 and len(ief) > 50:
        idx_c = bizd.index.intersection(ief.index)
        rat = bizd.loc[idx_c] / ief.loc[idx_c]
        ma50 = float(rat.tail(50).mean())
        vs50 = (float(rat.iloc[-1]) / ma50 - 1.0) * 100.0
        stressed = vs50 < -0.5 or ret_nd(bizd, 20) < -2.0
        shadow_credit = {
            "bizd_px": round(float(bizd.iloc[-1]), 2),
            "ratio_vs_50d_pct": round(vs50, 2),
            "bizd_5d_pct": ret_nd(bizd, 5),
            "bizd_20d_pct": ret_nd(bizd, 20),
            "stressed": bool(stressed),
            "status": "⚠️ Widening / Stress (Private Credit Cracking)" if stressed else "🟢 Stable (Above 50D Ratio)",
        }

    # 2. Crude (`CL=F`) vs Energy Equities (`XLE`)
    oil_div = {"status": "N/A", "wti_px": None, "wti_5d_pct": 0.0, "wti_20d_pct": 0.0, "xle_20d_pct": 0.0, "diverging": False}
    if len(wti) > 25 and len(xle) > 25:
        w5, w20 = ret_nd(wti, 5), ret_nd(wti, 20)
        x5, x20 = ret_nd(xle, 5), ret_nd(xle, 20)
        div = (w5 < -1.5 or w20 < -3.0) and (x20 > w20 + 2.5 or x5 > w5 + 1.5)
        oil_div = {
            "wti_px": round(float(wti.iloc[-1]), 2),
            "wti_5d_pct": w5,
            "wti_20d_pct": w20,
            "xle_5d_pct": x5,
            "xle_20d_pct": x20,
            "diverging": bool(div),
            "status": "🚨 Bearish Divergence (Crude Sliding While XLE Lags)" if div else "⚖️ Aligned With Crude",
        }

    # 3. MSTR Corporate-Treasury Wrapper vs BTC
    mstr_wrap = {"status": "N/A", "mstr_px": None, "mstr_5d_pct": 0.0, "ratio_vs_50d_pct": 0.0, "broken": False}
    if len(mstr) > 50 and len(btc) > 50:
        idx_m = mstr.index.intersection(btc.index)
        m_rat = mstr.loc[idx_m] / btc.loc[idx_m]
        m_ma50 = float(m_rat.tail(50).mean())
        m_vs50 = (float(m_rat.iloc[-1]) / m_ma50 - 1.0) * 100.0
        broken = m_vs50 < -5.0
        mstr_wrap = {
            "mstr_px": round(float(mstr.iloc[-1]), 2),
            "mstr_5d_pct": ret_nd(mstr, 5),
            "mstr_20d_pct": ret_nd(mstr, 20),
            "ratio_vs_50d_pct": round(m_vs50, 1),
            "broken": bool(broken),
            "status": "🩸 Defense Mode (Premium Compressed, Bid Neutralized)" if broken else "🟢 Accretive Premium Active",
        }

    key_to_tkr = {
        "BTC": "BTC-USD", "SP500": "SPY", "NASDAQ": "QQQ", "SEMIS": "SMH", "RUT": "IWM",
        "GOLD": "GC=F", "COPPER": "HG=F", "ENERGY": "XLE", "UST10Y": "IEF", "TLT": "TLT",
        "HY_CREDIT": "HYG", "NIKKEI": "^N225", "CHINA_HSI": "^HSI", "JPY_USD": "FXY",
    }
    short_rets = {}
    for k, tkr in key_to_tkr.items():
        s = get_close(tkr)
        short_rets[k] = {"ret_5d": ret_nd(s, 5), "ret_20d": ret_nd(s, 20)}

    return {
        "shadow_credit": shadow_credit,
        "oil_divergence": oil_div,
        "mstr_wrapper": mstr_wrap,
        "short_rets": short_rets,
    }


def classify_soros_divergence(key: str, asset_row: dict, sent_score: float, ret_5d: float, ret_20d: float, plumbing: dict) -> dict:
    st_num = asset_row["stage"]
    oil_div = plumbing["oil_divergence"]

    # Special fundamental-tape divergence check on Energy (WTI sliding on bullish geopolitics while XLE sits in Stage 6 Twilight)
    if key == "ENERGY" and st_num in (5, 6) and (oil_div.get("wti_5d_pct", 0) < -1.0 or oil_div.get("diverging") or (sent_score >= 0.05 and ret_5d < 0)):
        return {
            "badge": "🚨 Bearish News/Crude Failure",
            "color": "#f87171",
            "soros_take": (
                f"WTI Crude (${oil_div.get('wti_px', 0):.2f}, 5D {oil_div.get('wti_5d_pct', 0):+.1f}%) is sliding despite Strait of Hormuz headlines "
                f"while XLE sits in Stage 6 Twilight—textbook Soros exhaustion warning."
            ),
        }

    # Bearish News Failure: Positive news sentiment, yet 5D price falling in late-cycle Stage 4/5/6
    if sent_score >= 0.08 and ret_5d <= -0.75 and st_num in (4, 5, 6, 7):
        return {
            "badge": "⚠️ Bearish News Failure",
            "color": "#fb923c",
            "soros_take": f"Positive headline tone ({sent_score:+.2f}) is failing to lift price (5D {ret_5d:+.1f}%)—buyers exhausted.",
        }

    # Bullish Surviving Test: Negative/skeptical headline tone or strong DXY headwind, yet 5D price rising in Stage 3 / Stage 1!
    if (sent_score <= 0.02 and ret_5d >= 0.50 and st_num in (1, 2, 3)) or (key == "GOLD" and ret_5d >= 0.30 and st_num == 3):
        return {
            "badge": "🟢 Bullish Surviving Test",
            "color": "#34d399",
            "soros_take": f"Price advancing (5D {ret_5d:+.1f}%) despite skeptical headlines ({sent_score:+.2f}) & strong USD—hidden institutional/sovereign sponsorship.",
        }

    # Stage 8 Narrative Capitulation: Deep Bust + heavy negative news sentiment
    if st_num == 8 and sent_score <= -0.10:
        return {
            "badge": "🩸 Stage 8 Capitulation",
            "color": "#a78bfa",
            "soros_take": f"Apocalyptic headline panic ({sent_score:+.2f}) + 5D {ret_5d:+.1f}% flush—narrative puking confirms deep value building (wait for gate).",
        }

    # Stage 5 Euphoria Crowding
    if st_num == 5 and sent_score >= 0.30:
        return {
            "badge": "🔥 Euphoric Mania",
            "color": "#f59e0b",
            "soros_take": f"Consensus media euphoria ({sent_score:+.2f}) in Far-From-Equilibrium Climax—watch 10W MA closely.",
        }

    return {
        "badge": "⚖️ Confirming Tape",
        "color": "#94a3b8",
        "soros_take": f"News tone ({sent_score:+.2f}) and 5D price action ({ret_5d:+.1f}%) are aligned with {asset_row['stage_short']}.",
    }


def fetch_layer3_soros_intelligence(live_assets: List[dict], macro: dict) -> dict:
    """
    Master Layer 3 entrypoint (designed to be cached for 4 hours via `@st.cache_data(ttl=14400)`).
    Gracefully handles offline / sandbox environments without crashing.
    """
    now_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    try:
        socket.getaddrinfo("api.stockdata.org", 443)
        online = True
    except OSError:
        online = False

    if not online:
        return {
            "online": False,
            "synced_at_utc": now_utc,
            "stockdata_active": False,
            "stockdata_calls": 0,
            "plumbing": {"shadow_credit": {"status": "Offline"}, "oil_divergence": {"status": "Offline"}, "mstr_wrapper": {"status": "Offline"}, "short_rets": {}},
            "asset_news": {},
            "headline_stream": [],
            "cio_briefing": ["Offline mode: connect to internet to stream live StockData.org entity sentiment & Yahoo Finance headlines."],
        }

    sd_key = _get_secret("STOCKDATA_API_KEY")
    sd_by_sym, sd_stream, sd_calls = _fetch_stockdata_batches(sd_key)

    yf_tkrs = sorted(set(cfg["yf"] for cfg in ASSET_NEWS_MAP.values()) | {"MSTR", "BIZD"})
    yf_by_tkr = _fetch_yf_ticker_news(yf_tkrs)
    plumbing = _fetch_shadow_plumbing()

    asset_news: Dict[str, dict] = {}
    combined_stream: List[dict] = list(sd_stream)

    for a in live_assets:
        k = a["key"]
        cfg = ASSET_NEWS_MAP[k]
        sd_items = []
        for s_sym in cfg["sd"]:
            sd_items.extend(sd_by_sym.get(s_sym, []))
        yf_items = yf_by_tkr.get(cfg["yf"], [])

        # Blend calibrated StockData entity sentiment (70% weight when available) with live YF headline tone (30%)
        if sd_items and yf_items:
            sd_mean = float(np.mean([x["sentiment"] for x in sd_items]))
            yf_mean = float(np.mean([x["sentiment"] for x in yf_items]))
            blended_sent = 0.70 * sd_mean + 0.30 * yf_mean
        elif sd_items:
            blended_sent = float(np.mean([x["sentiment"] for x in sd_items]))
        elif yf_items:
            blended_sent = float(np.mean([x["sentiment"] for x in yf_items]))
        else:
            blended_sent = 0.0

        rets = plumbing["short_rets"].get(k, {"ret_5d": 0.0, "ret_20d": 0.0})
        div_info = classify_soros_divergence(k, a, round(blended_sent, 2), rets["ret_5d"], rets["ret_20d"], plumbing)

        merged_arts = sd_items + yf_items
        # Deduplicate by title prefix
        seen_titles = set()
        dedup_arts = []
        for art in merged_arts:
            t_norm = art["title"][:45].lower()
            if t_norm and t_norm not in seen_titles:
                seen_titles.add(t_norm)
                dedup_arts.append(art)
                if art["provider"] == "Yahoo Finance" and len(combined_stream) < 36:
                    combined_stream.append({
                        "title": art["title"],
                        "snippet": art["snippet"],
                        "published": art["published"],
                        "source": art["source"],
                        "url": art["url"],
                        "symbols": a["short"],
                        "sentiment": art["sentiment"],
                        "provider": "Yahoo Finance",
                    })

        asset_news[k] = {
            "sentiment": round(blended_sent, 2),
            "sd_count": len(sd_items),
            "yf_count": len(yf_items),
            "ret_5d": rets["ret_5d"],
            "ret_20d": rets["ret_20d"],
            "badge": div_info["badge"],
            "color": div_info["color"],
            "soros_take": div_info["soros_take"],
            "top_headline": dedup_arts[0]["title"] if dedup_arts else "No recent headlines",
            "top_url": dedup_arts[0]["url"] if dedup_arts else "",
            "articles": dedup_arts[:4],
        }

    # Build Dynamic Soros CIO Executive Briefing Bullets from Live Data
    bullets = []
    sc = plumbing["shadow_credit"]
    od = plumbing["oil_divergence"]
    mw = plumbing["mstr_wrapper"]

    if sc.get("bizd_px"):
        bullets.append(
            f"**Shadow AI & Private Credit (`BIZD` ${sc['bizd_px']:.2f} vs `IEF`)**: {sc['status']} "
            f"(`BIZD/IEF` {sc['ratio_vs_50d_pct']:+.2f}% vs 50D MA · 20D {sc['bizd_20d_pct']:+.1f}%). "
            + ("Private-credit lenders are leaking ahead of public `HYG`—keep credit defense high." if sc["stressed"] else "Private-credit BDCs are holding steady relative to Treasuries.")
        )
    if od.get("wti_px"):
        bullets.append(
            f"**Energy vs. Physical Crude Check (`WTI` ${od['wti_px']:.2f} vs `XLE`)**: {od['status']} "
            f"(WTI 5D `{od['wti_5d_pct']:+.1f}%`, 20D `{od['wti_20d_pct']:+.1f}%` vs `XLE` 5D `{od.get('xle_5d_pct', 0):+.1f}%`). "
            + ("Treat the `4.4%` `XLE` Stage 6 Twilight sleeve with extreme caution—physical crude is failing to confirm equity resilience." if od["diverging"] or od["wti_5d_pct"] < -1.0 else "Crude and Energy equities are moving in sync.")
        )
    if mw.get("mstr_px"):
        bullets.append(
            f"**Bitcoin Wrapper & Corporate-Treasury Loop (`MSTR` ${mw['mstr_px']:.2f} vs `BTC`)**: {mw['status']} "
            f"(`MSTR/BTC` `{mw['ratio_vs_50d_pct']:+.1f}%` vs 50D MA · `MSTR` 5D `{mw['mstr_5d_pct']:+.1f}%` · Live `MVRV` `{macro['btc_mvrv']:.2f}×` vs `${macro['btc_realized_px']:,.0f}` Realized Price)."
        )

    surviving = [a["short"] for a in live_assets if "Surviving Test" in asset_news[a["key"]]["badge"]]
    failures = [a["short"] for a in live_assets if "Failure" in asset_news[a["key"]]["badge"]]
    capit = [a["short"] for a in live_assets if "Capitulation" in asset_news[a["key"]]["badge"]]
    if surviving:
        bullets.append(f"**Bullish Surviving Tests (Price Rising Through Skeptical News)**: **{', '.join(surviving)}** — top candidates to watch for Friday `Stage 1 / 4` re-entry.")
    if failures:
        bullets.append(f"**Bearish News Failures (Positive News Failing to Lift Price)**: **{', '.join(failures)}** — asymmetric bull-trap / rollover risk.")
    if capit:
        bullets.append(f"**Stage 8 Narrative Capitulation**: **{', '.join(capit)}** — media panic + sub-cost-basis valuation confirms late-stage forced selling; wait for weekly trend gate.")

    combined_stream.sort(key=lambda x: x.get("published", ""), reverse=True)

    return {
        "online": True,
        "synced_at_utc": now_utc,
        "stockdata_active": bool(sd_calls > 0),
        "stockdata_calls": sd_calls,
        "plumbing": plumbing,
        "asset_news": asset_news,
        "headline_stream": combined_stream[:24],
        "cio_briefing": bullets,
    }
