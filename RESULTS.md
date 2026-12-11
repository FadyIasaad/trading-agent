# Trading Agent Results Log

## Baseline Findings (2026-12-11)
- **Weekly Optimizer Baseline (`state/optimized_params.json`, 94 symbols, 1m of 15m data):**
  - Average Profit Factor: `0.90` (25/94 symbols > 1.0)
  - Average Win Rate: `33.5%`
  - Average Total Return: `-2.14%`
  - **Conclusion:** Strategy profitability is **not yet statistically proven**. Keep `mode: paper` until Stage B (2-year backtest) & Stage C (150+ shadow/paper trades) pass acceptance gates.
- **First Live Paper Trades (2026-12-10):**
  - `SHOP`: Closed at `$146.16` (`-1.52%`, `-$36.16`)
  - `AMZN`: Closed at `$249.81` (`-1.49%`, `-$33.93`)
  - **Root Cause Fixed:** `test_default_state_valid` blocked CI/Run workflow after first open trade; closed-bar & market-hours gates were missing.

## Stage A & Stage C Implemented (v5.1)
- Decoupled CI (`.github/workflows/ci.yml`) from live trading execution (`.github/workflows/run.yml`).
- Added US Market Hours Gate, Data Freshness Check, and Closed-Bars-Only filtering (`src/market_data.py`).
- Added Multi-Bar Exit Scan & Mandatory EOD Intraday Flatten (`src/strategies.py`).
- Added Session-Aware VWAP & fixed Mean-Reversion oscillator confluence counting (`src/strategies.py`).
- Fixed Alpaca order cancellation before manual sell, fill polling, and position reconciliation (`src/broker.py`).
- Enabled Stage C Shadow Trading log & outcome resolution (`state/shadow_signals.csv` via `src/shadow.py`).
