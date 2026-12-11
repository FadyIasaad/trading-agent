# Architecture & Trading Decisions

1. **Paper-First Safety Gate:** Live trading (`mode: live`, `broker: alpaca`) is strictly locked behind `live_trading_confirmed: true` in `config/settings.yaml` AND `ALLOW_LIVE_TRADING=true` in environment secrets.
2. **CI Decoupled from Execution:** `ci.yml` runs lint/tests on code changes only; `run.yml` manages open trades independently so a test failure never leaves positions unmanaged.
3. **Closed Bars & Market Hours Only:** Decisions run only during regular NYSE hours on closed candles with verified freshness.
4. **PDT Guard Disabled (2026):** `enforce_pdt_guard` is `false` by default following the 2026 PDT rule repeal.
5. **Optimizer Params Gated:** `use_optimized_params` is `false` until forward/research validation proves out-of-sample expectancy > 0.15R.
6. **Shadow Trading Enabled:** Every candidate signal (taken or vetoed) is logged to `state/shadow_signals.csv` with virtual outcome resolution.
