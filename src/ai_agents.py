"""Multi-Agent AI Trading Committee with Parallel Consensus and automatic multi-provider fallback."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import requests

from src.config import AIAdvisorConfig, SpecializedAgentsConfig
from src.learning import TRADING_BOOKS_PLAYBOOK
from src.logger import get_logger
from src.news_sentiment import NewsSentimentReport
from src.strategies import MTF_NAMES_AR, REGIME_NAMES_AR, STRATEGY_NAMES_AR, TradeSignal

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
    provider_used: str = "deterministic"


class MultiAgentCommittee:
    """
    Coordinates 5 specialized AI agents to evaluate every fast trade signal and reflect on closed trades:
      1. Technical Analyst Agent (وكيل التحليل الفني)
      2. Macro & VIX Risk Agent (وكيل المخاطر ومؤشر الخوف VIX)
      3. Financial News Sentiment Agent (وكيل الأخبار ومشاعر السوق)
      4. Self-Learning Critic Agent (وكيل التطوير الذاتي)
      5. Portfolio Manager Judge Agent (وكيل مدير المحفظة)

    Supports Parallel Consensus across independent LLM families (e.g. Gemini + Cloudflare/Cohere)
    plus automatic fallback:
      Gemini -> Gemini 2.0 -> Gemini Key #2 -> Cloudflare Workers AI -> Cohere -> OpenAI -> Groq -> OpenRouter -> Local.
    """

    def __init__(
        self,
        config: AIAdvisorConfig,
        specialized_cfg: Optional[SpecializedAgentsConfig] = None,
    ) -> None:
        self.config = config
        self.specialized_cfg = specialized_cfg or SpecializedAgentsConfig()
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_key_2 = os.getenv("GEMINI_API_KEY_2", "").strip()
        self.cloudflare_account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        self.cloudflare_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        self.cohere_key = os.getenv("COHERE_API_KEY", "").strip()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.last_provider_used: str = "deterministic"

    @property
    def has_llm(self) -> bool:
        if not self.config.enabled:
            return False
        has_cf = bool(self.cloudflare_account_id and self.cloudflare_token)
        return bool(
            self.gemini_key
            or self.gemini_key_2
            or has_cf
            or self.cohere_key
            or self.openai_key
            or self.groq_key
            or self.openrouter_key
        )

    def _deterministic_committee(
        self,
        signal: TradeSignal,
        strategy_stats: dict[str, Any],
        open_positions_count: int,
        max_open_positions: int,
        news_report: Optional[NewsSentimentReport] = None,
        vix_level: Optional[float] = None,
        context_insights: Optional[dict[str, Any]] = None,
    ) -> CommitteeDecision:
        """Built-in 5-agent voting logic that works reliably with zero external API keys."""
        snap = signal.indicators_snapshot
        votes: list[AgentVote] = []

        # Agent 1: Technical Analyst
        rsi14 = snap.get("rsi_14", 50.0)
        vol_ratio = snap.get("volume_ratio", 1.0)
        if signal.base_score >= 0.70 and rsi14 < 78:
            tech_vote = AgentVote(
                "التحليل الفني",
                "APPROVE",
                0.85,
                f"توافق فني قوي (سيولة {vol_ratio:.2f}x).",
            )
        elif rsi14 >= 82:
            tech_vote = AgentVote(
                "التحليل الفني",
                "CAUTION",
                0.45,
                f"تشبع شرائي مرتفع (RSI={rsi14:.1f}).",
            )
        else:
            tech_vote = AgentVote(
                "التحليل الفني",
                "APPROVE",
                0.72,
                "إشارة دخول سريعة مناسبة.",
            )
        votes.append(tech_vote)

        # Agent 2: Macro & VIX Risk Agent
        atr_pct = snap.get("atr_pct", 0.5)
        if vix_level is not None and vix_level >= self.specialized_cfg.vix_panic_threshold:
            risk_vote = AgentVote(
                "المخاطر/VIX",
                "REJECT",
                0.25,
                f"مؤشر الخوف VIX مرتفع جداً ({vix_level:.1f}) — وضع ذعر بالسوق.",
            )
        elif vix_level is not None and vix_level >= self.specialized_cfg.vix_caution_threshold:
            risk_vote = AgentVote(
                "المخاطر/VIX",
                "CAUTION",
                0.55,
                f"مؤشر الخوف VIX مرتفع نسبياً ({vix_level:.1f}).",
            )
        elif atr_pct >= 3.5 or open_positions_count >= max_open_positions:
            risk_vote = AgentVote(
                "المخاطر/VIX",
                "REJECT",
                0.30,
                "تقلب مرتفع أو اكتمال الحد الأقصى للصفقات.",
            )
        else:
            vix_txt = f" | VIX={vix_level:.1f}" if vix_level is not None else ""
            risk_vote = AgentVote(
                "المخاطر/VIX",
                "APPROVE",
                0.82,
                f"عائد/مخاطرة 1:{signal.risk_reward_ratio:.2f}{vix_txt}.",
            )
        votes.append(risk_vote)

        # Agent 3: Financial News Sentiment Agent
        if news_report is not None:
            if news_report.score <= -0.45:
                news_vote = AgentVote(
                    "الأخبار",
                    "REJECT",
                    0.30,
                    f"أخبار سلبية مؤثرة على {signal.symbol}.",
                )
            elif news_report.score < -0.15:
                news_vote = AgentVote(
                    "الأخبار",
                    "CAUTION",
                    0.55,
                    "ميل إخباري سلبي خفيف.",
                )
            elif news_report.score >= 0.25:
                news_vote = AgentVote(
                    "الأخبار",
                    "APPROVE",
                    0.88,
                    "الأخبار ومشاعر السوق إيجابية.",
                )
            else:
                news_vote = AgentVote("الأخبار", "APPROVE", 0.72, "الأخبار محايدة ومستقرة.")
            votes.append(news_vote)

        # Agent 4: Self-Learning Critic Agent (incorporates Bayesian hour/regime history)
        total_trades = int(strategy_stats.get("total_trades", 0))
        pf = float(strategy_stats.get("profit_factor", 1.0))
        hour_trades = int((context_insights or {}).get("hour_trades", 0))
        hour_wr = float((context_insights or {}).get("hour_bayesian_win_rate_pct", 50.0))
        if total_trades >= 3 and pf < 0.85:
            learn_vote = AgentVote("التعلم الذاتي", "CAUTION", 0.45, f"معامل الربح منخفض ({pf:.2f}).")
        elif hour_trades >= 8 and hour_wr < 38.0:
            learn_vote = AgentVote(
                "التعلم الذاتي",
                "CAUTION",
                0.48,
                f"أداء الساعة تاريخياً ضعيف (نجاح بايزي {hour_wr:.0f}%).",
            )
        elif total_trades >= 3 and pf >= 1.25:
            learn_vote = AgentVote("التعلم الذاتي", "APPROVE", 0.90, f"سجل قوي (PF={pf:.2f}).")
        else:
            learn_vote = AgentVote("التعلم الذاتي", "APPROVE", 0.72, "أداء متوازن.")
        votes.append(learn_vote)

        # Agent 5: Portfolio Manager Consensus
        rejects = sum(1 for v in votes if v.vote == "REJECT")
        cautions = sum(1 for v in votes if v.vote == "CAUTION")
        avg_agent_score = sum(v.score for v in votes) / len(votes)
        adjusted_conf = min(0.98, max(0.10, round(0.65 * signal.confidence + 0.35 * avg_agent_score, 4)))
        approved = rejects == 0 and cautions < 2

        vote_line = " | ".join(
            f"{v.agent_name_ar}: {'✅' if v.vote == 'APPROVE' else '⚠️' if v.vote == 'CAUTION' else '❌'}"
            for v in votes
        )
        bull_pt = f"ثور (Bull): توافق {signal.strategy} بعائد/مخاطرة 1:{signal.risk_reward_ratio:.2f}"
        bear_pt = (
            f"دب (Bear): {'مخاطرة VIX مرتفعة' if (vix_level or 0) >= 24 else 'تقلب لحظي ضمن الحدود'}"
        )
        debate_note = f"{bull_pt} | {bear_pt} — " if self.config.enable_bull_bear_debate else ""
        summary = (
            f"لجنة الوكلاء ({vote_line}): {debate_note}"
            f"{'موافقة على الدخول السريع' if approved else 'تأجيل الصفقة لعدم اكتمال التوافق'}."
        )
        return CommitteeDecision(
            approved=approved,
            adjusted_confidence=adjusted_conf,
            used_llm=False,
            votes=votes,
            summary_ar=summary,
            provider_used="deterministic",
        )

    def _call_gemini(self, prompt: str, model_name: str, api_key: str | None = None) -> str:
        key = api_key or self.gemini_key
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={key}"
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
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    def _call_openai_compat(
        self,
        url: str,
        api_key: str,
        model_name: str,
        prompt: str,
        use_json_format: bool = True,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model_name,
            "temperature": 0.2,
            "messages": [{"role": "user", "content": prompt}],
        }
        if use_json_format:
            payload["response_format"] = {"type": "json_object"}
        resp = requests.post(url, headers=headers, json=payload, timeout=self.config.timeout_seconds)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _build_providers(self, prompt: str) -> list[tuple[str, str, Callable[[], str]]]:
        """Return ordered (family, provider_name, callable) entries for all configured LLMs."""
        providers: list[tuple[str, str, Callable[[], str]]] = []
        openai_url = "https://api.openai.com/v1/chat/completions"
        cohere_url = "https://api.cohere.ai/compatibility/v1/chat/completions"
        groq_url = "https://api.groq.com/openai/v1/chat/completions"
        or_url = "https://openrouter.ai/api/v1/chat/completions"

        if self.config.provider == "openai" and self.openai_key:
            model_oa = self.config.model if "gpt" in self.config.model else "gpt-4o-mini"
            providers.append(
                (
                    "openai",
                    "openai",
                    lambda m=model_oa: self._call_openai_compat(openai_url, self.openai_key, m, prompt),
                )
            )

        if self.gemini_key:
            providers.append(
                ("gemini", f"gemini:{self.config.model}", lambda m=self.config.model: self._call_gemini(prompt, m))
            )
            if self.config.model != "gemini-2.0-flash":
                providers.append(
                    ("gemini", "gemini:gemini-2.0-flash", lambda: self._call_gemini(prompt, "gemini-2.0-flash"))
                )

        if self.gemini_key_2:
            providers.append(
                (
                    "gemini",
                    f"gemini2:{self.config.model}",
                    lambda m=self.config.model: self._call_gemini(prompt, m, api_key=self.gemini_key_2),
                )
            )

        if self.cloudflare_account_id and self.cloudflare_token:
            cf_url = (
                f"https://api.cloudflare.com/client/v4/accounts/{self.cloudflare_account_id}"
                "/ai/v1/chat/completions"
            )
            providers.append(
                (
                    "cloudflare",
                    "cloudflare:llama-3.3-70b",
                    lambda: self._call_openai_compat(
                        cf_url,
                        self.cloudflare_token,
                        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                        prompt,
                        use_json_format=False,
                    ),
                )
            )

        if self.cohere_key:
            providers.append(
                (
                    "cohere",
                    "cohere:command-a-03-2025",
                    lambda: self._call_openai_compat(
                        cohere_url,
                        self.cohere_key,
                        "command-a-03-2025",
                        prompt,
                        use_json_format=False,
                    ),
                )
            )

        if self.openai_key and self.config.provider != "openai":
            providers.append(
                (
                    "openai",
                    "openai:gpt-4o-mini",
                    lambda: self._call_openai_compat(openai_url, self.openai_key, "gpt-4o-mini", prompt),
                )
            )

        if self.groq_key:
            providers.append(
                (
                    "groq",
                    "groq:llama-3.3-70b",
                    lambda: self._call_openai_compat(groq_url, self.groq_key, "llama-3.3-70b-versatile", prompt),
                )
            )

        if self.openrouter_key:
            providers.append(
                (
                    "openrouter",
                    "openrouter:llama-3.3-70b-free",
                    lambda: self._call_openai_compat(
                        or_url, self.openrouter_key, "meta-llama/llama-3.3-70b-instruct:free", prompt
                    ),
                )
            )
        return providers

    @staticmethod
    def _invoke_provider(provider_name: str, caller: Callable[[], str]) -> tuple[str, dict[str, Any] | None]:
        try:
            text = caller()
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                raise ValueError("No JSON object found in LLM response")
            return provider_name, json.loads(match.group(0))
        except Exception as exc:
            logger.warning("LLM provider '%s' failed (%s); continuing.", provider_name, exc)
            return provider_name, None

    def _call_llm_json(self, prompt: str) -> dict[str, Any] | None:
        """Try primary LLM and automatically fall back across alternative free/paid providers."""
        for _fam, provider_name, caller in self._build_providers(prompt):
            name, parsed = self._invoke_provider(provider_name, caller)
            if parsed is not None:
                self.last_provider_used = name
                return parsed

        self.last_provider_used = "deterministic"
        return None

    def _call_consensus_json(self, prompt: str) -> dict[str, Any] | None:
        """Query up to 2 independent LLM families in parallel for faster, unbiased consensus."""
        providers = self._build_providers(prompt)
        if not providers:
            self.last_provider_used = "deterministic"
            return None

        # Pick first provider from family 1 and first provider from a distinct family 2
        primary_fam, primary_name, primary_call = providers[0]
        secondary = next(((f, n, c) for f, n, c in providers[1:] if f != primary_fam), None)

        if secondary is None:
            return self._call_llm_json(prompt)

        _sec_fam, sec_name, sec_call = secondary
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(self._invoke_provider, primary_name, primary_call)
            fut_b = pool.submit(self._invoke_provider, sec_name, sec_call)
            name_a, res_a = fut_a.result()
            name_b, res_b = fut_b.result()

        if res_a is not None and res_b is not None:
            approved_a = bool(res_a.get("approved", True))
            approved_b = bool(res_b.get("approved", True))
            delta_a = float(res_a.get("confidence_delta", 0.0))
            delta_b = float(res_b.get("confidence_delta", 0.0))
            sum_a = str(res_a.get("summary_ar", "")).strip()
            sum_b = str(res_b.get("summary_ar", "")).strip()
            merged = dict(res_a)
            merged["approved"] = approved_a and approved_b
            merged["confidence_delta"] = round((delta_a + delta_b) / 2.0, 4)
            if sum_a and sum_b and sum_b != sum_a:
                merged["summary_ar"] = f"{sum_a} | رأي ثانٍ ({name_b.split(':')[0]}): {sum_b}"
            self.last_provider_used = f"consensus({name_a}+{name_b})"
            return merged

        if res_a is not None:
            self.last_provider_used = name_a
            return res_a
        if res_b is not None:
            self.last_provider_used = name_b
            return res_b

        # Both primary family slots failed -> fall back sequentially across remaining providers
        tried = {primary_name, sec_name}
        for _fam, pname, pcall in providers:
            if pname in tried:
                continue
            name, parsed = self._invoke_provider(pname, pcall)
            if parsed is not None:
                self.last_provider_used = name
                return parsed

        self.last_provider_used = "deterministic"
        return None

    def review_signal(
        self,
        signal: TradeSignal,
        strategy_stats: dict[str, Any],
        recent_lessons: list[dict[str, Any]],
        open_positions_count: int,
        max_open_positions: int,
        news_report: Optional[NewsSentimentReport] = None,
        vix_level: Optional[float] = None,
        context_insights: Optional[dict[str, Any]] = None,
    ) -> CommitteeDecision:
        """Run the Multi-Agent AI Committee review on a candidate fast trade signal."""
        base_decision = self._deterministic_committee(
            signal,
            strategy_stats,
            open_positions_count,
            max_open_positions,
            news_report=news_report,
            vix_level=vix_level,
            context_insights=context_insights,
        )
        if not self.has_llm:
            return base_decision

        news_info = (
            f"المشاعر: {news_report.label_ar} ({news_report.score}) | العناوين: {news_report.headlines}"
            if news_report
            else "غير متوفرة"
        )
        playbook_txt = "\n".join(f"  - {rule}" for rule in TRADING_BOOKS_PLAYBOOK)
        context_txt = json.dumps(context_insights or {}, ensure_ascii=False)
        prompt = f"""أنت لجنة وكلاء ذكاء اصطناعي متخصصة في التداول السريع تضم:
1) وكيل التحليل الفني
2) وكيل المخاطر ومؤشر الخوف VIX
3) وكيل الأخبار ومشاعر السوق المالية
4) وكيل التعلم الذاتي (يتعلم من الصفقات الحقيقية، إشارات الشادو المرفوضة، الساعات، والكتب الكمية)

قواعد الكتب الكمية المعتمدة (Playbook):
{playbook_txt}

قيّم فرصة التداول السريعة التالية وأعد JSON فقط بدون أي نص إضافي:
- السهم: {signal.symbol} | الاستراتيجية: {STRATEGY_NAMES_AR.get(signal.strategy, signal.strategy)}
- حالة السوق: {REGIME_NAMES_AR.get(signal.regime, signal.regime)}
- الاتجاه اليومي (MTF): {MTF_NAMES_AR.get(signal.daily_bias, signal.daily_bias)}
- مؤشر الخوف VIX: {vix_level if vix_level is not None else 'غير متاح'}
- الأخبار ومشاعر السوق: {news_info}
- سعر الدخول: {signal.entry_price} | الوقف: {signal.stop_loss} | الهدف: {signal.take_profit}
- الربح المتوقع: +{signal.expected_profit_pct}% | المخاطرة: -{signal.risk_pct}% | R:R = 1:{signal.risk_reward_ratio}
- المدة القصوى للصفقة: {signal.max_hold_hours} ساعات
- المؤشرات: {json.dumps(signal.indicators_snapshot, ensure_ascii=False)}
- أسباب الدخول: {json.dumps(signal.reasons_ar, ensure_ascii=False)}
- إحصائيات الاستراتيجية: {json.dumps(strategy_stats, ensure_ascii=False)}
- سياق الساعات والأنظمة والـ Shadow (بايزي): {context_txt}
- آخر الدروس: {json.dumps(recent_lessons[-5:], ensure_ascii=False)}

طبّق مناظرة سريعة بين:
- وكيل المتفائلين (Bull): أقوى سبب لصعود السهم الآن.
- وكيل المتشائمين / محامي الشيطان (Bear): أخطر فخ أو مقاومة قد تفشل الصفقة.
ثم يحكم مدير المخاطر بالقرار النهائي.

أعد JSON بهذا الشكل بالضبط:
{{
  "approved": true,
  "confidence_delta": 0.05,
  "technical_vote": "APPROVE",
  "risk_vote": "APPROVE",
  "news_vote": "APPROVE",
  "learning_vote": "APPROVE",
  "bull_case_ar": "حجة الصعود في جملة واحدة",
  "bear_case_ar": "مخاطرة الهبوط أو الفخ المحتمل في جملة واحدة",
  "summary_ar": "ملخص الحكم النهائي بالعربية (جملتين كحد أقصى) يجمع المناظرة وقرار المخاطر."
}}
"""
        data = self._call_consensus_json(prompt)
        if not data:
            return base_decision

        llm_approved = bool(data.get("approved", True))
        if not self.config.allow_ai_veto:
            llm_approved = True

        delta = max(-0.15, min(0.15, float(data.get("confidence_delta", 0.0))))
        adjusted_conf = min(0.99, max(0.10, round(signal.confidence + delta, 4)))

        votes = [
            AgentVote("التحليل الفني", str(data.get("technical_vote", "APPROVE")), adjusted_conf, ""),
            AgentVote("المخاطر/VIX", str(data.get("risk_vote", "APPROVE")), adjusted_conf, ""),
            AgentVote("الأخبار", str(data.get("news_vote", "APPROVE")), adjusted_conf, ""),
            AgentVote("التعلم الذاتي", str(data.get("learning_vote", "APPROVE")), adjusted_conf, ""),
        ]
        summary_ar = str(data.get("summary_ar", "")).strip() or base_decision.summary_ar
        return CommitteeDecision(
            approved=llm_approved and base_decision.approved,
            adjusted_confidence=adjusted_conf,
            used_llm=True,
            votes=votes,
            summary_ar=summary_ar,
            provider_used=self.last_provider_used,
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

        prompt = f"""أنت وكيل التطوير الذاتي (Self-Reflection AI Agent) في نظام تداول سريع.
أُغلقت الصفقة التالية للتو:
- السهم: {symbol} | الاستراتيجية: {STRATEGY_NAMES_AR.get(strategy, strategy)}
- سعر الدخول: {entry_price} -> سعر الخروج: {exit_price}
- النتيجة: {pnl_usd:+.2f}$ ({pnl_pct:+.2f}%) | مضاعف المخاطرة: {r_multiple:+.2f}R
- سبب الإغلاق: {reason_ar}
- أقصى ربح عائم (MFE): +{mfe_pct:.2f}% | أقصى تراجع عائم (MAE): -{mae_pct:.2f}%

أعد JSON فقط يحتوي على درس عملي واحد مختصر بالعربية لتحسين الصفقات السريعة القادمة:
{{
  "lesson_ar": "جملة أو جملتان عمليتان بالعربية."
}}
"""
        data = self._call_llm_json(prompt)
        if not data:
            return ""
        return str(data.get("lesson_ar", "")).strip()
