# Trading Agent v5.2 (Stage A + Stage C)

Automated US equities paper/live trading pipeline built with Python, GitHub Actions, Telegram alerts, and multi-agent verification.

## Current Version & Architecture (v5.2)
- **CI Separation (`.github/workflows/ci.yml`):** Lint (`ruff`) and tests (`pytest`) run on `push`/`pull_request` only and never block open-position management.
- **Market Gates (`src/market_data.py`):** Regular US market-hours gate (`America/New_York`), data freshness check, and closed-bars-only filtering (no repainting).
- **Multi-Bar Exit & EOD Flatten (`src/strategies.py`):** Scans all missed closed bars since `last_checked_utc`, applies gap-aware Stop-Loss, Take-Profit, Auto Break-Even, and mandatory intraday EOD flatten 15 minutes before close.
- **Indicators & Risk (`src/risk.py`, `src/strategies.py`):** Session-aware VWAP, independent signal-family confluence, sector correlation cap (`max_positions_per_sector: 1`), earnings blackout, and triple-lock live safety (`mode: live`, `broker: alpaca`, `live_trading_confirmed: true`, `ALLOW_LIVE_TRADING=true`).
- **Stage C Shadow Trading (`src/shadow.py`):** Logs every taken and vetoed signal to `state/shadow_signals.csv` and resolves virtual outcomes (`TP_FIRST`, `SL_FIRST`, `TIMEOUT`).
- **Optimizer Gate:** `execution.use_optimized_params` is `false` until forward/walk-forward validation proves edge.
