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
