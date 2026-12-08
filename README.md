# Sorosian Reflexivity Cycle & Two-Layer Macro Allocator

Dynamic, self-updating **Streamlit** macro dashboard and multi-decade backtest engine spanning **14 standard global macro assets** (`1928–Present`).

## Live Architecture (Gate vs. Dial vs. Live News Overlay — Zero Confusion)
1. **Layer 1 — Price/Volatility Cycle Spine (Binary Directional Gate `0` or `1`)**:
   - **Enter (`Stage 1 / 2`)**: Friday weekly close above **both** the `40-Week SMA` and `10-Week SMA`.
   - **Hold (`Stages 2–6`)**: Ride trends through `Stage 3 Secondary Test` pullbacks while the `40W SMA` holds.
   - **Exit to Cash (`Stage 7 / 8`)**: Two consecutive weekly closes `< 40W SMA` or a single decisive break `< -0.35σ` sweeps the sleeve into **3-Month US T-Bills (`SGOV` / `BIL`)**.
2. **Layer 2 — First-Principles Soros–Druckenmiller Reflexivity Engine (`0.42×` to `1.45×` Continuous Dial)**:
   - **Pillar 1 (40% · Manipulative Function $x = \phi(y)$)**: Causal 52W rolling z-scores of Credit Spreads (`HYG / IEF`), `US 10Y Yield`, and `DXY` Dollar Liquidity—with asset-class-specific polarity across Equities/Crypto, Cyclical Commodities (`Energy`, `Copper`), Monetary Gold, Safe-Haven Duration (`TLT`, `IEF`), and Carry-Unwind FX (`FXY` Long Yen).
   - **Pillar 2 (30% · VaR & Margin De-Grossing)**: Causal 52W z-scores of `VIX`, `MOVE` bond volatility, and each asset's `10W / 40W` realized-volatility spike ratio.
   - **Pillar 3 (30% · Orthogonal `104W` Cognitive Stretch, Washout Asymmetry & Live BTC On-Chain `MVRV`)**: Measures 2-year (`104W`) secular equilibrium stretch, post-Stage-8 washout recovery, **live CoinMetrics v4 On-Chain `CapMVRVCur` & Network Realized Price** (using a causal 4-year `208W` rolling log-MVRV z-score to adapt to diminishing cycle peaks), and **two-way feedback coupling** (`Δ13W FCI` choke divergence vs. early trend amplification).
3. **Layer 3 — Live News-vs.-Price Divergence & Shadow-Plumbing Overlay (`soros_news_layer3.py`)**:
   - Kept **strictly separate** from the 64-year backtested Layer 1 + Layer 2 weights so short-history news APIs never contaminate long-horizon performance.
   - Blends batched **StockData.org** entity sentiment (`STOCKDATA_API_KEY` via private `.streamlit/secrets.toml` or Streamlit Cloud Secrets, cached every 4h) with parallel **Yahoo Finance** live ticker news across all 14 macro sleeves.
   - Tracks 3 cross-market Soros blind spots (`BIZD / IEF` Private Credit & Shadow AI Debt, `WTI Crude vs. XLE` Energy Divergence, and `MSTR / BTC` Corporate-Treasury Wrapper Reflexivity), classifies per-asset News-vs.-Price Divergence (`Bearish News Failure`, `Bullish Surviving Test`, `Stage 8 Capitulation`), and generates a live **Soros CIO Briefing**.
4. **V2 Anti-Hindsight Triple-Lock Option Spread Engine (`soros_option_scanner.py`)**:
   - **100% Defined-Risk `75-DTE` ATM-Anchored Bull Call Debit Spreads** funded strictly out of risk-free 3M T-Bill interest (`0.50%` per-trade risk budget; zero naked directional buying, zero top-picking bear puts).
   - **Red-Teamed & Out-of-Sample Validated (`1928–2026`, `130,000+` daily bars + `1990–2026` Real `VIX` + Strict `T+1` Execution Lag + `6%–8%` Slippage)**: `+15.5%` EV/trade Pre-2000 (`1928–1999`), **`+15.9%` EV/trade in 26-Year Blind Out-of-Sample (`2000–2026`)** (`+22.5%` T+0 close EV; `+20.1%` de-clustered across `143` independent macro events, `t = 3.15`, `p < 0.002`).
   - **Universe & Two Cycle Playbooks (`10` Validated Growth, Real-Commodity & Crypto Sleeves; Bonds/FX excluded)**:
     - **Playbook A — Surviving Washout Bottom (`gate == 0`, Below `40W` MA)**: `≥ 1.50σ` washout + Lock 2 `Bullish Surviving Test` → ATM-anchored `75-DTE` Call Spread toward the `40W` Baton Handoff.
     - **Playbook B — Virgin Bull-Support Pullback (`gate == 1`, Rising `200D` MA)**: Fast `≤ -2.0σ` flush onto a **Virgin `200-Day` SMA (`≥ 126D` untouched)** or **Virgin Horizontal Breakout Shelf** → ATM-anchored `75-DTE` Call Spread back to the swing high.
     - **2-Day `10D-Vol` Invalidation Stop**: Every ticket specifies a causal 2-consecutive-close volatility-scaled floor stop (`-1.0 × trailing_10D_vol`) to salvage `~60%` of remaining time value if support breaks.

## Self-Updating Data Pipeline
- Ships with 98 years of stitched total-return + spot history (`data_long/`, `data_layer2/`) for `<0.5s` cold starts, and self-bootstraps 1928–Present online when run in clean cloud environments.
- Every 30 minutes (`@st.cache_data(ttl=1800)`) or on clicking **⚡ Sync Live Market Data Now**, `live_data_loader.py` delta-fetches live daily bars from **Yahoo Finance** (`yfinance`) and **CoinMetrics Community v4 REST API** (`community-api.coinmetrics.io`), while `soros_news_layer3.py` refreshes live headlines and entity sentiment (`ttl=14400`).

## Automated Daily George Soros Post-Close CIO Memo (Weekdays 1:15 PM PT / 4:15 PM ET)
- `.github/workflows/daily_soros_memo.yml` runs automatically every weekday at **1:15 PM `America/Los_Angeles`** (`4:15 PM ET`, right after the US market close, handling PST/PDT automatically) and can also be triggered anytime via **Actions → Run workflow** or **🎩 Refresh Soros Memo Now** inside the app.
- `daily_soros_cio.py` synthesizes all 14 sleeves, Layer 3 entity sentiment, cross-market shadow plumbing (`BIZD/IEF`, `WTI vs XLE`, `MSTR/BTC`), macro RSS wires (Fed, CNBC, MarketWatch), and day-over-day diffs vs. yesterday's memo using **Gemini API + Google Search Grounding**, committing `data_memos/latest_memo.json` and `data_memos/memo_history.json` so https://soros-reflexivity.streamlit.app/ updates automatically.
- **Required GitHub Actions & Streamlit Cloud Secrets**:
  - `GEMINI_API_KEY` — Google AI Studio API key (`https://aistudio.google.com/apikey`)
  - `STOCKDATA_API_KEY` — StockData.org entity-sentiment key

## Run Locally
```bash
pip install -r requirements.txt
# Optional: add STOCKDATA_API_KEY and GEMINI_API_KEY to .streamlit/secrets.toml (gitignored)
streamlit run app.py
```
