"""Multi-Agent AI Trading Committee (Technical, Risk/Regime, Self-Learning Critic, Manager)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import requests

from src.config import AIAdvisorConfig
from src.logger import get_logger
from src.strategies import REGIME_NAMES_AR, STRATEGY_NAMES_AR, TradeSignal

logger = get_logger(__name__)


@dataclass
class AgentVote:
    agent_name_ar: str
    vote: str  # "APPROVE" | "CAUTION" | "REJECT"
    score: float
    comment_ar: str


@dataclass
class CommitteeDecision:
    approved: bool
    adjusted_confidence: float
    used_llm: bool
    votes: list[AgentVote] = field(default_factory=list)
    summary_ar: str = ""


class MultiAgentCommittee:
    """
    Coordinates 4 specialized AI agents to evaluate every trade signal and reflect on closed trades:
      1. Technical Analyst Agent (وكيل التحليل الفني)
      2. Risk & Market Regime Agent (وكيل المخاطر وحالة السوق)
      3. Self-Learning Critic Agent (وكيل التطوير الذاتي)
      4. Portfolio Manager Judge Agent (وكيل مدير المحفظة)
    Uses Gemini or OpenAI LLM when API key is available, with deterministic multi-agent fallback.
    """

    def __init__(self, config: AIAdvisorConfig) -> None:
        self.config = config
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    @property
    def has_llm(self) -> bool:
        if not self.config.enabled:
            return False
        if self.config.provider == "gemini" and self.gemini_key:
            return True
        if self.config.provider == "openai" and self.openai_key:
            return True
        return bool(self.gemini_key or self.openai_key)

    def _deterministic_committee(
        self,
        signal: TradeSignal,
        strategy_stats: dict[str, Any],
        open_positions_count: int,
        max_open_positions: int,
    ) -> CommitteeDecision:
        """Built-in multi-agent voting logic that works reliably with zero external API keys."""
        snap = signal.indicators_snapshot
        votes: list[AgentVote] = []

        # Agent 1: Technical Analyst
        rsi14 = snap.get("rsi_14", 50.0)
        vol_ratio = snap.get("volume_ratio", 1.0)
        if signal.base_score >= 0.72 and rsi14 < 78:
            tech_vote = AgentVote(
                "وكيل التحليل الفني",
                "APPROVE",
                0.85,
                f"توافق فني قوي (الزخم والاتجاه داعمان، سيولة {vol_ratio:.2f}x).",
            )
        elif rsi14 >= 82:
            tech_vote = AgentVote(
                "وكيل التحليل الفني",
                "CAUTION",
                0.45,
                f"تشبع شرائي مرتفع (RSI={rsi14:.1f}) مما قد يسبب تصحيحاً مؤقتاً.",
            )
        else:
            tech_vote = AgentVote(
                "وكيل التحليل الفني",
                "APPROVE",
                0.70,
                "الإشارات الفنية إيجابية ومستوى الدخول مناسب.",
            )
        votes.append(tech_vote)

        # Agent 2: Risk & Regime Agent
        atr_pct = snap.get("atr_pct", 1.5)
        if signal.risk_reward_ratio >= 2.0 and atr_pct < 3.5:
            risk_vote = AgentVote(
                "وكيل المخاطر",
                "APPROVE",
                0.85,
                f"نسبة عائد لمخاطرة ممتازة (1:{signal.risk_reward_ratio:.2f}) وتقلب منضبط ({atr_pct:.1f}%).",
            )
        elif atr_pct >= 4.0 or open_positions_count >= max_open_positions:
            risk_vote = AgentVote(
                "وكيل المخاطر",
                "REJECT",
                0.30,
                f"تقلب السوق مرتفع ({atr_pct:.1f}%) أو تم بلوغ الحد الأقصى للصفقات.",
            )
        else:
            risk_vote = AgentVote(
                "وكيل المخاطر",
                "APPROVE",
                0.70,
                f"مخاطرة محسوبة ({signal.risk_pct:.2f}%) وعائد متوقع ({signal.expected_profit_pct:.2f}%).",
            )
        votes.append(risk_vote)

        # Agent 3: Self-Learning Critic Agent
        total_trades = int(strategy_stats.get("total_trades", 0))
        pf = float(strategy_stats.get("profit_factor", 1.0))
        wr = float(strategy_stats.get("win_rate_pct", 0.0))
        if total_trades >= 3 and pf < 0.85:
            learn_vote = AgentVote(
                "وكيل التعلم الذاتي",
                "CAUTION",
                0.45,
                f"أداء الاستراتيجية الأخير ضعيف (معامل ربح {pf:.2f})؛ يُفضل توخي الحذر.",
            )
        elif total_trades >= 3 and pf >= 1.25:
            learn_vote = AgentVote(
                "وكيل التعلم الذاتي",
                "APPROVE",
                0.90,
                f"سجل الاستراتيجية قوي (نسبة نجاح {wr:.0f}%، معامل ربح {pf:.2f}).",
            )
        else:
            learn_vote = AgentVote(
                "وكيل التعلم الذاتي",
                "APPROVE",
                0.72,
                "الاستراتيجية في مرحلة التقييم وبوزن متوازن.",
            )
        votes.append(learn_vote)

        # Agent 4: Portfolio Manager Consensus
        rejects = sum(1 for v in votes if v.vote == "REJECT")
        cautions = sum(1 for v in votes if v.vote == "CAUTION")
        avg_agent_score = sum(v.score for v in votes) / len(votes)
        adjusted_conf = min(0.98, max(0.10, round(0.65 * signal.confidence + 0.35 * avg_agent_score, 4)))
        approved = rejects == 0 and cautions < 2

        vote_line = " | ".join(
            f"{v.agent_name_ar}: {'✅' if v.vote == 'APPROVE' else '⚠️' if v.vote == 'CAUTION' else '❌'}"
            for v in votes
        )
        summary = (
            f"قرار لجنة الوكلاء ({vote_line}): "
            f"{'موافقة على الدخول' if approved else 'تأجيل الصفقة لعدم اكتمال التوافق'}."
        )
        return CommitteeDecision(
            approved=approved,
            adjusted_confidence=adjusted_conf,
            used_llm=False,
            votes=votes,
            summary_ar=summary,
        )

    def _call_llm_json(self, prompt: str) -> dict[str, Any] | None:
        """Call configured LLM (Gemini or OpenAI) and parse strict JSON response."""
        try:
            if (self.config.provider == "gemini" and self.gemini_key) or (
                not self.openai_key and self.gemini_key
            ):
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.config.model}:generateContent?key={self.gemini_key}"
                )
                payload = {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseMimeType": "application/json",
                    },
                }
                resp = requests.post(url, json=payload, timeout=self.config.timeout_seconds)
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            elif self.openai_key:
                url = "https://api.openai.com/v1/chat/completions"
                headers = {
                    "Authorization": f"Bearer {self.openai_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.config.model if "gpt" in self.config.model else "gpt-4o-mini",
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                }
                resp = requests.post(
                    url, headers=headers, json=payload, timeout=self.config.timeout_seconds
                )
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"]
            else:
                return None

            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                return None
            return json.loads(match.group(0))
        except Exception as exc:
            logger.warning("AI Agents LLM call failed (%s); falling back to quantitative committee.", exc)
            return None

    def review_signal(
        self,
        signal: TradeSignal,
        strategy_stats: dict[str, Any],
        recent_lessons: list[dict[str, Any]],
        open_positions_count: int,
        max_open_positions: int,
    ) -> CommitteeDecision:
        """Run the Multi-Agent AI Committee review on a candidate trade signal."""
        base_decision = self._deterministic_committee(
            signal, strategy_stats, open_positions_count, max_open_positions
        )
        if not self.has_llm:
            return base_decision

        prompt = f"""أنت لجنة وكلاء ذكاء اصطناعي للتداول (AI Trading Agents Committee) تضم:
1) وكيل التحليل الفني
2) وكيل إدارة المخاطر وحالة السوق
3) وكيل التعلم الذاتي ومراجعة الدروس السابقة
4) مدير المحفظة (اتخاذ القرار النهائي)

قيّم فرصة التداول التالية وأعد النتيجة بصيغة JSON فقط بدون أي نص إضافي:
- السهم: {signal.symbol}
- الاستراتيجية: {STRATEGY_NAMES_AR.get(signal.strategy, signal.strategy)}
- حالة السوق: {REGIME_NAMES_AR.get(signal.regime, signal.regime)}
- سعر الدخول: {signal.entry_price} | وقف الخسارة: {signal.stop_loss} | الهدف: {signal.take_profit}
- نسبة الربح المتوقعة: +{signal.expected_profit_pct}% | نسبة المخاطرة: -{signal.risk_pct}%
- العائد/المخاطرة: 1:{signal.risk_reward_ratio}
- المؤشرات الفنية: {json.dumps(signal.indicators_snapshot, ensure_ascii=False)}
- أسباب الدخول الأولية: {json.dumps(signal.reasons_ar, ensure_ascii=False)}
- إحصائيات الاستراتيجية: {json.dumps(strategy_stats, ensure_ascii=False)}
- آخر الدروس المستفادة: {json.dumps(recent_lessons[-3:], ensure_ascii=False)}

أعد JSON بهذا الشكل بالضبط:
{{
  "approved": true,
  "confidence_delta": 0.05,
  "technical_vote": "APPROVE",
  "risk_vote": "APPROVE",
  "learning_vote": "APPROVE",
  "summary_ar": "ملخص واضح ومختصر بالعربية (جملتين كحد أقصى) يوضح رأي وكلاء الذكاء الاصطناعي في الصفقة."
}}
"""
        data = self._call_llm_json(prompt)
        if not data:
            return base_decision

        llm_approved = bool(data.get("approved", True))
        if not self.config.allow_ai_veto:
            llm_approved = True

        delta = max(-0.15, min(0.15, float(data.get("confidence_delta", 0.0))))
        adjusted_conf = min(0.99, max(0.10, round(signal.confidence + delta, 4)))

        votes = [
            AgentVote("وكيل التحليل الفني", str(data.get("technical_vote", "APPROVE")), adjusted_conf, ""),
            AgentVote("وكيل المخاطر", str(data.get("risk_vote", "APPROVE")), adjusted_conf, ""),
            AgentVote("وكيل التعلم الذاتي", str(data.get("learning_vote", "APPROVE")), adjusted_conf, ""),
        ]
        summary_ar = str(data.get("summary_ar", "")).strip() or base_decision.summary_ar
        return CommitteeDecision(
            approved=llm_approved and base_decision.approved,
            adjusted_confidence=adjusted_conf,
            used_llm=True,
            votes=votes,
            summary_ar=summary_ar,
        )

    def reflect_on_closed_trade(
        self,
        symbol: str,
        strategy: str,
        entry_price: float,
        exit_price: float,
        pnl_usd: float,
        pnl_pct: float,
        r_multiple: float,
        reason_ar: str,
        mae_pct: float,
        mfe_pct: float,
    ) -> str:
        """Ask the AI Reflection Agent for a concise Arabic lesson learned after a trade closes."""
        if not self.has_llm:
            return ""

        prompt = f"""أنت وكيل التطوير الذاتي (Self-Reflection AI Agent) في نظام تداول آلي.
أُغلقت الصفقة التالية للتو:
- السهم: {symbol}
- الاستراتيجية: {STRATEGY_NAMES_AR.get(strategy, strategy)}
- سعر الدخول: {entry_price} -> سعر الخروج: {exit_price}
- النتيجة: {pnl_usd:+.2f}$ ({pnl_pct:+.2f}%) | مضاعف المخاطرة: {r_multiple:+.2f}R
- سبب الإغلاق: {reason_ar}
- أقصى ربح عائم خلال الصفقة (MFE): +{mfe_pct:.2f}% | أقصى تراجع عائم (MAE): -{mae_pct:.2f}%

أعد JSON فقط يحتوي على درس عملي واحد مختصر بالعربية لتحسين الصفقات القادمة:
{{
  "lesson_ar": "جملة أو جملتان عمليتان بالعربية توضح ماذا تعلم النظام من هذه الصفقة."
}}
"""
        data = self._call_llm_json(prompt)
        if not data:
            return ""
        return str(data.get("lesson_ar", "")).strip()
