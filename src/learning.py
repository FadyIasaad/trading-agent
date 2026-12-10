"""Self-improving adaptive learning engine that tracks performance and tunes strategy weights."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.config import LearningConfig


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


class LearningMemory(BaseModel):
    schema_version: int = 1
    updated_at: str = ""
    strategies: dict[str, StrategyMetrics] = Field(
        default_factory=lambda: {
            "trend_following": StrategyMetrics(),
            "mean_reversion": StrategyMetrics(),
            "momentum_breakout": StrategyMetrics(),
        }
    )
    recent_lessons: list[dict[str, Any]] = Field(default_factory=list)


class LearningEngine:
    """Learns from closed trades, adapts strategy weights, and auto-throttles weak tactics."""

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
                    "ينصح بتفعيل الوقف المتحرك بشكل أسرع لحماية الأرباح."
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
