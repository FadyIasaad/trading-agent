"""Forward Lab Statistical Engine: Day-Block Bootstrap, Random Twins Delta, Holm Correction, & Weekly Report."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from research.variants import ALL_VARIANTS, SWING_ETFS, evaluate_variants_for_symbol
from src.config import load_settings
from src.logger import get_logger
from src.market_data import compute_indicators, fetch_universe_parallel
from src.notify import send_telegram_message

logger = get_logger(__name__)


def block_bootstrap_ci(
    day_deltas: list[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low_95, ci_high_95) using day-level block bootstrap."""
    if not day_deltas:
        return 0.0, 0.0, 0.0
    arr = np.asarray(day_deltas, dtype=float)
    mean_val = float(np.mean(arr))
    if len(arr) < 2:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    n = len(arr)
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means[i] = float(np.mean(sample))
    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return round(mean_val, 4), round(ci_low, 4), round(ci_high, 4)


def holm_bonferroni_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni multiple-testing correction across variants."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p_val) in enumerate(sorted_items):
        adj = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, adj)
        adjusted[key] = round(running_max, 4)
    return adjusted


def analyze_forward_lab(
    signals_path: str | Path = "research/data/signals.csv",
    outcomes_path: str | Path = "research/data/outcomes.csv",
) -> list[dict[str, Any]]:
    """Aggregate resolved signals vs Random Twins per variant using day-level bootstrap."""
    sig_file = Path(signals_path)
    out_file = Path(outcomes_path)
    if not sig_file.exists() or not out_file.exists():
        return []

    with sig_file.open("r", encoding="utf-8", newline="") as h:
        signals = {r["signal_id"]: r for r in csv.DictReader(h) if r.get("signal_id")}
    with out_file.open("r", encoding="utf-8", newline="") as h:
        outcomes = list(csv.DictReader(h))

    twin_r_by_parent: dict[str, list[float]] = {}
    for o in outcomes:
        if str(o.get("is_twin", "false")).lower() == "true" and o.get("twin_of"):
            try:
                twin_r_by_parent.setdefault(o["twin_of"], []).append(float(o["R_net"]))
            except ValueError:
                continue

    by_variant_day: dict[str, dict[str, list[float]]] = {v: {} for v in ALL_VARIANTS}
    by_variant_raw: dict[str, list[tuple[str, float, float]]] = {v: [] for v in ALL_VARIANTS}

    for o in outcomes:
        if str(o.get("is_twin", "false")).lower() == "true":
            continue
        sid = o.get("signal_id", "")
        sig = signals.get(sid)
        if not sig:
            continue
        variant = sig.get("variant", "V0")
        if variant not in by_variant_day:
            continue
        try:
            r_net = float(o["R_net"])
            day = o["entry_ts"][:10]
        except (ValueError, KeyError):
            continue

        twins = twin_r_by_parent.get(sid, [])
        twin_mean = sum(twins) / len(twins) if twins else 0.0
        delta = r_net - twin_mean
        by_variant_day[variant].setdefault(day, []).append(delta)
        by_variant_raw[variant].append((day, r_net, delta))

    results: list[dict[str, Any]] = []
    p_vals: dict[str, float] = {}

    for v in ALL_VARIANTS:
        raw_rows = by_variant_raw[v]
        if not raw_rows:
            continue
        days_map = by_variant_day[v]
        day_deltas = [sum(vals) / len(vals) for _, vals in sorted(days_map.items())]
        mean_delta, ci_low, ci_high = block_bootstrap_ci(day_deltas)

        mid = len(day_deltas) // 2
        half1 = sum(day_deltas[:mid]) / max(1, mid) if mid > 0 else mean_delta
        half2 = sum(day_deltas[mid:]) / max(1, len(day_deltas) - mid) if len(day_deltas) > mid else mean_delta
        half_consistent = (half1 > 0 and half2 > 0) or len(day_deltas) < 4

        mean_r = round(sum(r[1] for r in raw_rows) / len(raw_rows), 3)
        hit_rate = round(100.0 * sum(1 for r in raw_rows if r[1] > 0) / len(raw_rows), 1)
        # Approximate one-sided p-value from normal z-score on day deltas
        std_d = float(np.std(day_deltas, ddof=1)) if len(day_deltas) > 1 else 1.0
        se_d = max(1e-6, std_d / np.sqrt(max(1, len(day_deltas))))
        z = mean_delta / se_d
        p_approx = float(0.5 * np.math.erfc(z / np.sqrt(2.0))) if hasattr(np.math, "erfc") else 0.5
        p_vals[v] = max(0.0001, min(1.0, p_approx))

        results.append(
            {
                "variant": v,
                "n_signals": len(raw_rows),
                "n_days": len(day_deltas),
                "mean_R": mean_r,
                "hit_rate": hit_rate,
                "delta_vs_twins": mean_delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "half_consistent": half_consistent,
            }
        )

    adj_p = holm_bonferroni_adjust(p_vals)
    for row in results:
        row["holm_p"] = adj_p.get(row["variant"], 1.0)
    return results


def run_swing_etf_check() -> dict[str, int]:
    """Run B3 low-cost 1D & 1h evaluation across SWING_ETFS."""
    settings = load_settings("config/settings.yaml")
    etf_list = sorted(SWING_ETFS)
    counts = {"1h_signals": 0, "1D_signals": 0}
    now_utc = datetime.now(timezone.utc)

    for tf, key in (("1h", "1h_signals"), ("1D", "1D_signals")):
        raw_map = fetch_universe_parallel(etf_list, broker=settings.broker, timeframe=tf, max_workers=6)
        for sym, df in raw_map.items():
            ind = compute_indicators(df)
            variants = evaluate_variants_for_symbol(
                symbol=sym,
                df=ind,
                settings=settings,
                now_utc=now_utc,
                timeframe=tf,
            )
            counts[key] += len(variants)
    return counts


def write_weekly_report(
    results: list[dict[str, Any]],
    swing_counts: dict[str, int] | None = None,
    report_path: str | Path = "research/reports/weekly_report.md",
) -> Path:
    """Write weekly Forward Lab Markdown report."""
    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Forward Lab Weekly Report ({now_str})",
        "",
        "| Variant | Signals | Days | Mean R | Hit% | Delta vs Twins | 95% CI | Holm p | Consistent |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['variant']} | {r['n_signals']} | {r['n_days']} | {r['mean_R']:+.3f} | "
            f"{r['hit_rate']:.1f}% | {r['delta_vs_twins']:+.3f} | "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['holm_p']:.4f} | "
            f"{'YES' if r['half_consistent'] else 'NO'} |"
        )
    if not results:
        lines.append("| (collecting data) | 0 | 0 | 0.000 | 0.0% | +0.000 | [0, 0] | 1.0000 | - |")

    if swing_counts:
        lines.extend(
            [
                "",
                f"- **B3 Dual-Speed ETF Scan:** 1h signals={swing_counts.get('1h_signals', 0)}, "
                f"1D signals={swing_counts.get('1D_signals', 0)}",
            ]
        )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    results = analyze_forward_lab()
    swing_counts = run_swing_etf_check()
    report_file = write_weekly_report(results, swing_counts=swing_counts)
    logger.info("Weekly Forward Lab report saved to %s", report_file)

    settings = load_settings("config/settings.yaml")
    if settings.alerts.telegram_enabled:
        top_txt = (
            f"أقوى متغير: <b>{results[0]['variant']}</b> (Delta={results[0]['delta_vs_twins']:+.3f}R)"
            if results
            else "جارٍ تجميع الإشارات الأولية (أقل من العينة المطلوبة بعد)."
        )
        send_telegram_message(
            f"🔬 <b>تقرير المختبر الأمامي الأسبوعي (Forward Lab)</b>\n"
            f"{top_txt}\n"
            f"تم تحديث التقرير في <code>research/reports/weekly_report.md</code>."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
