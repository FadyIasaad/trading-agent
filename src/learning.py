"""Self-improving adaptive learning engine that learns from trades, shadow signals, hours/regimes, and trading books."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import LearningConfig

TRADING_BOOKS_PLAYBOOK: list[str] = [
    "اقطع الخسارة فوراً عند 1R ولا تحرك الوقف للخلف أبداً (Van Tharp / Elder).",
    "لا تشترِ الارتداد العكسي (Mean Reversion) في اتجاه يومي هابط بدون دعم VWAP أو تشبع RSI قوي (Connors).",
    "الاختراق الحقيقي يتطلب سيولة >= 1.5x المتوسط؛ الاختراق بلا سيولة فخ شائع (O'Neil / Minervini).",
    "عند وصول الربح العائم MFE إلى +1.5R، أمّن الصفقة أو فعّل الوقف المتحرك لحماية المكاسب.",
    "راقب جودة الساعات (NY 9:30-11:00 و 15:00-16:00) وتجنب الساعات ذات التوقع السلبي تاريخياً (Chan).",
]


class StrategyMetrics(BaseModel):
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    total_pnl: float = 0.0
    r_multiples: list[float] = Field(default_factory=list)
    weight: float = 1.0
    disabled: bool = False

    @property
    def win_rate(self) -> float:
        return (self.wins / self.total_trades) * 100.0 if self.total_trades > 0 else 0.0

    @property
    def profit_factor(self) -> float:
        if self.gross_loss <= 0:
            return 2.0 if self.gross_profit > 0 else 1.0
        return self.gross_profit / self.gross_loss

    @property
    def avg_r(self) -> float:
        return sum(self.r_multiples) / len(self.r_multiples) if self.r_multiples else 0.0


class ContextBucketStats(BaseModel):
    trades: int = 0
    wins: int = 0
    losses: int = 0
    r_sum: float = 0.0

    @property
    def avg_r(self) -> float:
        return self.r_sum / self.trades if self.trades > 0 else 0.0

    def bayesian_win_rate(self, prior_wins: float = 5.0, prior_losses: float = 5.0) -> float:
        return ((self.wins + prior_wins) / (self.trades + prior_wins + prior_losses)) * 100.0


class LearningMemory(BaseModel):
    schema_version: int = 2
    updated_at: str = ""
    strategies: dict[str, StrategyMetrics] = Field(
        default_factory=lambda: {
            "trend_following": StrategyMetrics(),
            "mean_reversion": StrategyMetrics(),
            "momentum_breakout": StrategyMetrics(),
        }
    )
    recent_lessons: list[dict[str, Any]] = Field(default_factory=list)
    context_stats: dict[str, ContextBucketStats] = Field(default_factory=dict)
    synced_shadow_ids: list[str] = Field(default_factory=list)
    shadow_stats: dict[str, int] = Field(
        default_factory=lambda: {
            "resolved_total": 0,
            "resolved_wins": 0,
            "vetoed_would_win": 0,
            "vetoed_would_lose": 0,
        }
    )


class LearningEngine:
    """Learns from closed trades, shadow/vetoed signals, hourly/regime buckets, and trading book rules."""

    def __init__(
        self,
        config: LearningConfig,
        path: str | Path = "state/learning.json",
    ) -> None:
        self.config = config
        self.path = Path(path)
        self.memory = self._load()

    def _load(self) -> LearningMemory:
        if not self.path.exists():
            return LearningMemory(updated_at=datetime.now(timezone.utc).isoformat())
        with self.path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        mem = LearningMemory.model_validate(raw)
        for strat in ("trend_following", "mean_reversion", "momentum_breakout"):
            mem.strategies.setdefault(strat, StrategyMetrics())
        return mem

    def save(self) -> None:
        self.memory.updated_at = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.memory.model_dump(mode="json")

        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get_weights(self) -> dict[str, float]:
        return {name: m.weight for name, m in self.memory.strategies.items()}

    def get_disabled_strategies(self) -> list[str]:
        return [name for name, m in self.memory.strategies.items() if m.disabled]

    def get_playbook_rules(self) -> list[str]:
        return list(TRADING_BOOKS_PLAYBOOK)

    def get_strategy_summary(self, strategy: str) -> dict[str, Any]:
        m = self.memory.strategies.get(strategy, StrategyMetrics())
        return {
            "strategy": strategy,
            "total_trades": m.total_trades,
            "win_rate_pct": round(m.win_rate, 1),
            "profit_factor": round(m.profit_factor, 2),
            "avg_r": round(m.avg_r, 2),
            "weight": round(m.weight, 2),
            "disabled": m.disabled,
        }

    def _update_context_bucket(self, key: str, r_val: float) -> None:
        bucket = self.memory.context_stats.setdefault(key, ContextBucketStats())
        bucket.trades += 1
        if r_val > 0:
            bucket.wins += 1
        else:
            bucket.losses += 1
        bucket.r_sum = round(bucket.r_sum + r_val, 4)

    def get_context_insights(self, strategy: str, regime: str, hour_ny: int) -> dict[str, Any]:
        """Return Bayesian-smoothed win rates and expectancy for strategy/regime/hour."""
        combo_key = f"{strategy}|{regime}|{hour_ny}"
        hour_key = f"hour|{hour_ny}"
        regime_key = f"regime|{regime}"

        combo = self.memory.context_stats.get(combo_key, ContextBucketStats())
        hour_b = self.memory.context_stats.get(hour_key, ContextBucketStats())
        regime_b = self.memory.context_stats.get(regime_key, ContextBucketStats())

        return {
            "combo_key": combo_key,
            "combo_trades": combo.trades,
            "combo_bayesian_win_rate_pct": round(combo.bayesian_win_rate(), 1),
            "combo_avg_r": round(combo.avg_r, 3),
            "hour_ny": hour_ny,
            "hour_trades": hour_b.trades,
            "hour_bayesian_win_rate_pct": round(hour_b.bayesian_win_rate(), 1),
            "hour_avg_r": round(hour_b.avg_r, 3),
            "regime": regime,
            "regime_trades": regime_b.trades,
            "regime_bayesian_win_rate_pct": round(regime_b.bayesian_win_rate(), 1),
            "shadow_stats": dict(self.memory.shadow_stats),
        }

    def sync_from_shadow_and_outcomes(
        self,
        shadow_path: str | Path = "state/shadow_signals.csv",
        outcomes_path: str | Path = "research/data/outcomes.csv",
    ) -> int:
        """Ingest resolved shadow signals and Forward Lab outcomes into multi-horizon memory."""
        seen = set(self.memory.synced_shadow_ids)
        added = 0

        s_path = Path(shadow_path)
        if s_path.exists():
            with s_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    if str(row.get("outcome_status", "")).upper() != "RESOLVED":
                        continue
                    row_id = f"shadow|{row.get('timestamp_utc', '')}|{row.get('symbol', '')}|{row.get('strategy', '')}"
                    if row_id in seen:
                        continue
                    try:
                        r_val = float(row.get("r_multiple", 0.0) or 0.0)
                    except ValueError:
                        continue
                    strat = str(row.get("strategy", "unknown"))
                    regime = str(row.get("regime", "UNKNOWN"))
                    hour_str = str(row.get("session_hour_ny", "10") or "10")
                    decision = str(row.get("decision", ""))

                    self._update_context_bucket(f"{strat}|{regime}|{hour_str}", r_val)
                    self._update_context_bucket(f"hour|{hour_str}", r_val)
                    self._update_context_bucket(f"regime|{regime}", r_val)

                    self.memory.shadow_stats["resolved_total"] = self.memory.shadow_stats.get("resolved_total", 0) + 1
                    if r_val > 0:
                        self.memory.shadow_stats["resolved_wins"] = self.memory.shadow_stats.get("resolved_wins", 0) + 1
                        if decision.startswith("VETO_"):
                            self.memory.shadow_stats["vetoed_would_win"] = (
                                self.memory.shadow_stats.get("vetoed_would_win", 0) + 1
                            )
                    else:
                        if decision.startswith("VETO_"):
                            self.memory.shadow_stats["vetoed_would_lose"] = (
                                self.memory.shadow_stats.get("vetoed_would_lose", 0) + 1
                            )

                    seen.add(row_id)
                    self.memory.synced_shadow_ids.append(row_id)
                    added += 1

        o_path = Path(outcomes_path)
        if o_path.exists():
            with o_path.open("r", encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    sig_id = str(row.get("signal_id", "")).strip()
                    if not sig_id:
                        continue
                    row_id = f"lab|{sig_id}"
                    if row_id in seen:
                        continue
                    try:
                        r_val = float(row.get("R_net", 0.0) or 0.0)
                    except ValueError:
                        continue
                    variant = str(row.get("variant", "unknown"))
                    self._update_context_bucket(f"variant|{variant}", r_val)
                    seen.add(row_id)
                    self.memory.synced_shadow_ids.append(row_id)
                    added += 1

        if added > 0:
            self.memory.synced_shadow_ids = self.memory.synced_shadow_ids[-500:]
            self.save()
        return added

    def record_closed_trade(
        self,
        symbol: str,
        strategy: str,
        pnl_usd: float,
        pnl_pct: float,
        r_multiple: float,
        reason_code: str,
        mae_pct: float,
        mfe_pct: float,
        ai_lesson_ar: str = "",
        regime: str = "UNKNOWN",
        hour_ny: int | None = None,
    ) -> str:
        """Update strategy metrics, recalibrate adaptive weight, and return Arabic learning note."""
        metrics = self.memory.strategies.setdefault(strategy, StrategyMetrics())
        metrics.total_trades += 1
        metrics.total_pnl = round(metrics.total_pnl + pnl_usd, 2)
        if pnl_usd > 0:
            metrics.wins += 1
            metrics.gross_profit = round(metrics.gross_profit + pnl_usd, 2)
        else:
            metrics.losses += 1
            metrics.gross_loss = round(metrics.gross_loss + abs(pnl_usd), 2)

        metrics.r_multiples.append(round(r_multiple, 3))
        if len(metrics.r_multiples) > self.config.window_trades:
            metrics.r_multiples = metrics.r_multiples[-self.config.window_trades :]

        if hour_ny is not None:
            self._update_context_bucket(f"{strategy}|{regime}|{hour_ny}", r_multiple)
            self._update_context_bucket(f"hour|{hour_ny}", r_multiple)
        if regime != "UNKNOWN":
            self._update_context_bucket(f"regime|{regime}", r_multiple)

        old_weight = metrics.weight
        note_ar = ""

        if self.config.enabled and metrics.total_trades >= self.config.min_trades_for_adaptation:
            # Adaptive weight from rolling Profit Factor and Win Rate
            pf_score = min(2.0, max(0.3, metrics.profit_factor))
            wr_score = metrics.win_rate / 50.0  # 50% win rate -> 1.0
            target_weight = 0.6 * (0.7 + 0.3 * pf_score) + 0.4 * (0.7 + 0.3 * wr_score)
            new_weight = max(self.config.min_weight, min(self.config.max_weight, target_weight))
            metrics.weight = round(0.7 * old_weight + 0.3 * new_weight, 3)

            # Auto-throttle if enough trades and profit factor collapses
            if (
                metrics.total_trades >= self.config.window_trades
                and metrics.profit_factor < self.config.min_profit_factor
            ):
                metrics.disabled = True
                note_ar = (
                    f"تم إيقاف الاستراتيجية مؤقتاً بسبب انخفاض معامل الربح إلى {metrics.profit_factor:.2f}."
                )
            elif metrics.weight > old_weight + 0.01:
                note_ar = (
                    f"تم رفع وزن الاستراتيجية من {old_weight:.2f} إلى {metrics.weight:.2f} "
                    f"لتحسن الأداء (نسبة نجاح {metrics.win_rate:.0f}%)."
                )
            elif metrics.weight < old_weight - 0.01:
                note_ar = (
                    f"تم خفض وزن الاستراتيجية من {old_weight:.2f} إلى {metrics.weight:.2f} "
                    f"لتقليل المخاطرة وتحسين الانتقاء."
                )
            else:
                note_ar = f"وزن الاستراتيجية مستقر عند {metrics.weight:.2f} (نسبة نجاح {metrics.win_rate:.0f}%)."
        else:
            note_ar = (
                f"جاري جمع البيانات ({metrics.total_trades}/{self.config.min_trades_for_adaptation} صفقات) "
                "قبل تعديل أوزان الاستراتيجية."
            )

        # Deterministic lesson if AI lesson wasn't provided
        lesson = ai_lesson_ar.strip()
        if not lesson:
            if reason_code == "STOP_LOSS" and mfe_pct >= 1.5:
                lesson = (
                    f"الصفقة وصلت لربح عائم +{mfe_pct:.1f}% قبل التراجع؛ "
                    "ينصح بتفعيل الوقف المتحرك بشكل أسرع لحماية الأرباح (قاعدة MFE)."
                )
            elif reason_code == "TAKE_PROFIT":
                lesson = "تحقق الهدف بنجاح؛ توافق المؤشرات الفنية وحالة السوق كان ممتازاً."
            elif reason_code == "TIME_STOP":
                lesson = "الصفقة استغرقت المدة المحددة دون اختراق قوي؛ سيتم إعطاء أولوية أعلى للزخم والسيولة."
            else:
                lesson = note_ar

        self.memory.recent_lessons.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol": symbol,
                "strategy": strategy,
                "regime": regime,
                "hour_ny": hour_ny,
                "pnl_usd": round(pnl_usd, 2),
                "pnl_pct": round(pnl_pct, 2),
                "r_multiple": round(r_multiple, 2),
                "reason": reason_code,
                "lesson_ar": lesson,
            }
        )
        self.memory.recent_lessons = self.memory.recent_lessons[-30:]
        self.save()
        return f"{note_ar} {lesson}".strip()
