# Pre-Registration: Forward Lab (Phase B Alternative)

- **Repository:** `FadyIasaad/trading-agent`
- **Pre-Registration Date:** 2026-12-11
- **Status:** Committed prior to Forward Lab data collection (no post-hoc rule changes allowed).

## 1. Registered Variants (V0–V11 Only)
| ID | Description | Timeframe |
|---|---|---|
| V0 | Current 3 strategies baseline | 15m |
| V1 | V0 blocking Mean Reversion in `TRENDING_DOWN` | 15m |
| V2 | V0 requiring `SPY` > `EMA50` (1h/context) | 15m |
| V3 | V0 excluding first 30m & last 30m of NY session | 15m |
| V4 | V0 with mandatory EOD flatten 15m before close | 15m |
| V5 | V0 requiring >= 3 independent indicator families | 15m |
| V6 | Trend Following strategy only | 15m |
| V7 | Mean Reversion only when daily bias is `BULLISH` | 15m |
| V8 | V0 on 10 liquid ETFs only | 15m |
| V9 | V0 logic on 1h timeframe | 1h |
| V10 | Swing Trend Following on daily ETFs | 1D |
| V11 | Swing RSI(2) Mean Reversion above SMA(200) on daily ETFs | 1D |

## 2. Controls
1. **Random Twins (3–5 per signal):** Same symbol, date, and session time bucket, randomized entry bar, identical exit barriers.
2. **SPY Benchmark:** Buy-and-hold SPY return over the exact same `[entry_ts, exit_ts]` holding window.

## 3. Decision Metric & Acceptance Gates
- **Primary Unit:** Trading day (block bootstrap by day for 95% CI to handle intraday correlation).
- **Decision Metric:** `delta = mean(R_net_variant) - mean(R_net_twins)` after symbol-liquidity-adjusted slippage.
- **Minimum Sample:** At least **150 resolved signals** and **30 distinct trading days** per variant.
- **Fixed Review Dates:** Week 4, Week 8, and Week 12 only (no daily peeking decisions).
- **Multiple Testing:** Holm-Bonferroni correction across the 12 variants + first-half vs. second-half positive sign consistency.
- **Promotion Rule:** Lower bound of 95% CI of `delta > 0`, outperforms SPY over the same window, and positive in both halves.
- **Kill Rule:** Any variant whose upper bound of 95% CI is `< 0` at Week 8 is retired.
