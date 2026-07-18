"""Semantic synthesizer — analyzes multi-model responses via a judge agent.

V4 improvements over V3:
- Jinja2 custom templates (not hardcoded JSON format)
- Default template: V3's consensus/divergence/insight JSON
- User can specify custom template file via config
- Fully async (V3 was sync)
- 4-layer JSON parse fallback chain preserved from V3

Usage:
    synth = Synthesizer(judge_agent=some_agent)
    report = await synth.synthesize(prompt, round_results)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from .protocol import (
    SynthesisConsensus,
    SynthesisDivergence,
    SynthesisInsight,
    SynthesisReport,
    SynthesisStatus,
)

if TYPE_CHECKING:
    from .graph import Agent
    from .message import Message

# ── Default Jinja2 template (V3-compatible) ────────────────────────

DEFAULT_SYNTHESIS_TEMPLATE = """你是一个审议裁判。请分析以下多个AI模型对同一问题的回答，生成结构化合成报告。

## 原始问题
{{ prompt }}

## 各模型回答
{{ answers }}

## 请输出JSON格式的合成报告
{
  "executive_summary": "一句话总结各方结论",
  "consensus": [
    {"point": "共识点", "agreed_by": ["model1", "model2"], "confidence": "high"}
  ],
  "divergences": [
    {"point": "分歧点", "positions": {"model1": "立场A", "model2": "立场B"}, "critical": false}
  ],
  "insights": [
    {"point": "独特洞察", "provider_name": "model1", "category": "技术方案"}
  ]
}

只输出JSON，不要其他文字。"""

RETRY_TEMPLATE = """你上次的输出不是有效的JSON。请严格按照以下JSON格式重新输出合成报告。

## 原始问题
{{ prompt }}

## 各模型回答
{{ answers }}

## 必须输出以下格式的纯JSON（不要markdown代码块，不要额外文字）：
{
  "executive_summary": "一句话总结",
  "consensus": [{"point": "...", "agreed_by": ["name1"], "confidence": "high|medium|low"}],
  "divergences": [{"point": "...", "positions": {"name1": "立场", "name2": "立场"}, "critical": true/false}],
  "insights": [{"point": "...", "provider_name": "name", "category": "分类"}]
}

只输出JSON："""


# ── Template Loading ───────────────────────────────────────────────


def _load_custom_template(path: str | Path) -> str:
    """Load a custom Jinja2 template from a file.

    Args:
        path: Path to a .jinja2 or .txt template file.

    Returns:
        The template string.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If the file is empty.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Template file not found: {p}")
    content = p.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Template file is empty: {p}")
    return content


# ── Synthesizer ────────────────────────────────────────────────────


class Synthesizer:
    """Semantic synthesizer using a judge agent to produce SynthesisReport.

    V4 features:
    - Supports Jinja2 custom templates for flexible synthesis formats
    - Default template produces V3-compatible consensus/divergence/insight JSON
    - 4-layer JSON parse fallback: direct → code block → brace extraction → cleanup
    - Fully async

    Args:
        judge_agent: The V4 Agent used as judge for synthesis (may be None).
        template: Optional custom Jinja2 template string.
        template_path: Optional path to a custom Jinja2 template file.
                       (takes precedence over ``template`` if both provided)
    """

    MAX_RETRIES = 2

    def __init__(
        self,
        judge_agent: Optional["Agent"] = None,
        template: Optional[str] = None,
        template_path: Optional[str | Path] = None,
    ):
        self._judge = judge_agent
        self._template_path = template_path

        if template_path:
            self._synthesis_template = _load_custom_template(template_path)
            # Use the same template for retry if custom
            self._retry_template = RETRY_TEMPLATE
        elif template:
            self._synthesis_template = template
            self._retry_template = RETRY_TEMPLATE
        else:
            self._synthesis_template = DEFAULT_SYNTHESIS_TEMPLATE
            self._retry_template = RETRY_TEMPLATE

        # Compile Jinja2 templates
        try:
            from jinja2 import Template

            self._synth_jinja = Template(self._synthesis_template)
            self._retry_jinja = Template(self._retry_template)
        except ImportError:
            self._synth_jinja = None
            self._retry_jinja = None

    @property
    def judge_model(self) -> str:
        """The model used by the judge agent, or empty string if none."""
        if self._judge is not None and hasattr(self._judge, "model"):
            return getattr(self._judge, "model", "unknown")
        return ""

    # ── Public API ─────────────────────────────────────────────────

    async def synthesize(
        self,
        prompt: str,
        round_messages: dict[str, list["Message"]],
    ) -> SynthesisReport:
        """Synthesize multi-round deliberation results into a structured report.

        Args:
            prompt: The original user question.
            round_messages: Dict mapping node_id → list[Message] from
                            GraphExecutor.run() output.

        Returns:
            A SynthesisReport with consensus, divergences, and insights.
        """
        # 1. Build answers text from messages
        answers_text = self._build_answers_text(round_messages)
        if not answers_text.strip():
            return self._build_empty_report("All rounds produced no valid responses")

        # 2. Render the synthesis prompt
        synthesis_prompt = self._render_template(
            self._synth_jinja,
            self._synthesis_template,
            prompt=prompt,
            answers=answers_text,
        )

        # 3. First attempt
        raw = await self._call_judge(synthesis_prompt)
        parsed = self._parse_json(raw)
        if parsed is not None:
            return self._build_report(parsed, status=SynthesisStatus.SUCCESS)

        # 4. Retry loop (up to MAX_RETRIES)
        for _attempt in range(self.MAX_RETRIES):
            retry_prompt = self._render_template(
                self._retry_jinja,
                self._retry_template,
                prompt=prompt,
                answers=answers_text,
            )
            raw = await self._call_judge(retry_prompt)
            parsed = self._parse_json(raw)
            if parsed is not None:
                return self._build_report(parsed, status=SynthesisStatus.SUCCESS)

        # 5. Fallback — manual report construction
        return self._build_fallback(prompt, round_messages)

    # ── Internal: Judge Call ───────────────────────────────────────

    async def _call_judge(self, synthesis_prompt: str) -> str:
        """Call the judge agent and return raw text."""
        if self._judge is None:
            raise RuntimeError("No judge agent configured for synthesis")

        from .message import Message

        # Build a single-turn conversation for the judge
        user_msg = Message.text_message(text=synthesis_prompt, role="user")
        try:
            response = await self._judge.respond([user_msg])
            if response.error:
                raise RuntimeError(
                    f"Judge agent returned error: {response.error.message}"
                )
            return response.text
        except Exception as e:
            raise RuntimeError(f"Judge agent call failed: {e}") from e

    # ── Internal: Answer Assembly ──────────────────────────────────

    def _build_answers_text(
        self, round_messages: dict[str, list["Message"]]
    ) -> str:
        """Build a structured text summary of all agent responses.

        Args:
            round_messages: GraphExecutor output: {node_id: [Message, ...]}

        Returns:
            Formatted markdown string with all responses.
        """
        # Import Message for type checking
        from .message import Message

        parts: list[str] = []
        for node_id, messages in round_messages.items():
            # Determine round type from node_id (heuristic)
            round_label = self._node_label(node_id)
            parts.append(f"\n### {round_label}")
            for msg in messages:
                if not isinstance(msg, Message):
                    continue
                agent_name = msg.agent_id or "unknown"
                model_name = msg.model or "unknown"
                if msg.error:
                    parts.append(
                        f"\n**{agent_name}** ({model_name}): "
                        f"[Error: {msg.error.message}]\n"
                    )
                elif msg.text:
                    parts.append(
                        f"\n**{agent_name}** ({model_name}):\n{msg.text}\n"
                    )
        return "\n".join(parts)

    @staticmethod
    def _node_label(node_id: str) -> str:
        """Human-readable label for a graph node ID."""
        node_id_lower = node_id.lower()
        if "initial" in node_id_lower or "round1" in node_id_lower:
            return f"第1轮 — 初始回答 ({node_id})"
        elif "critique" in node_id_lower or "round2" in node_id_lower:
            return f"第2轮 — 批判分析 ({node_id})"
        elif "revise" in node_id_lower or "round3" in node_id_lower:
            return f"第3轮 — 修订回答 ({node_id})"
        elif "judge" in node_id_lower or "synthes" in node_id_lower:
            return f"合成 ({node_id})"
        else:
            return f"节点: {node_id}"

    # ── Internal: Template Rendering ───────────────────────────────

    @staticmethod
    def _render_template(
        jinja_tpl: Any,
        fallback_text: str,
        **variables: str,
    ) -> str:
        """Render a Jinja2 template or fall back to simple substitution.

        Args:
            jinja_tpl: Compiled Jinja2 Template or None.
            fallback_text: Raw template string for fallback rendering.
            **variables: Template variables.

        Returns:
            Rendered string.
        """
        if jinja_tpl is not None:
            return jinja_tpl.render(**variables)

        # Fallback: simple ``{{ var }}`` substitution
        result = fallback_text
        for key, value in variables.items():
            result = result.replace(f"{{{{ {key} }}}}", value)
        return result

    # ── Internal: JSON Parsing (4-layer fallback) ──────────────────

    @staticmethod
    def _parse_json(text: str) -> Optional[dict[str, Any]]:
        """Extract a JSON object from LLM output using 4-layer fallback.

        Layers:
        1. Direct ``json.loads()`` on full text
        2. Extract from ```json … ``` code block
        3. Find first ``{`` / last ``}`` and parse
        4. Clean trailing commas before parsing
        """
        if not text:
            return None

        # Layer 1: direct parse
        try:
            return json.loads(text.strip())  # type: ignore[no-any-return]
        except json.JSONDecodeError:
            pass

        # Layer 2: extract from markdown code block
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if m:
            try:
                return json.loads(m.group(1).strip())  # type: ignore[no-any-return]
            except json.JSONDecodeError:
                pass

        # Layer 3: find first { and last }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])  # type: ignore[no-any-return]
            except json.JSONDecodeError:
                pass

        # Layer 4: clean trailing commas
        if start != -1 and end > start:
            try:
                candidate = text[start : end + 1]
                cleaned = re.sub(r",\s*}", "}", candidate)
                cleaned = re.sub(r",\s*]", "]", cleaned)
                return json.loads(cleaned)  # type: ignore[no-any-return]
            except (json.JSONDecodeError, UnboundLocalError):
                pass

        return None

    # ── Internal: Report Builders ──────────────────────────────────

    def _build_report(
        self, data: dict[str, Any], status: SynthesisStatus
    ) -> SynthesisReport:
        """Build a SynthesisReport from parsed JSON data."""
        consensus = [
            SynthesisConsensus(
                point=c.get("point", ""),
                agreed_by=c.get("agreed_by", []),
                confidence=c.get("confidence", "medium"),
            )
            for c in data.get("consensus", [])
        ]
        divergences = [
            SynthesisDivergence(
                point=d.get("point", ""),
                positions=d.get("positions", {}),
                critical=d.get("critical", False),
            )
            for d in data.get("divergences", [])
        ]
        insights = [
            SynthesisInsight(
                point=i.get("point", ""),
                provider_name=i.get("provider_name", ""),
                category=i.get("category", ""),
            )
            for i in data.get("insights", [])
        ]
        return SynthesisReport(
            executive_summary=data.get("executive_summary", ""),
            consensus=consensus,
            divergences=divergences,
            insights=insights,
            judge_model=self.judge_model,
            status=status,
        )

    def _build_empty_report(self, reason: str) -> SynthesisReport:
        """Build an empty report when no valid responses exist."""
        return SynthesisReport(
            executive_summary=f"Cannot generate synthesis: {reason}",
            consensus=[],
            divergences=[],
            insights=[],
            judge_model=self.judge_model,
            status=SynthesisStatus.EMPTY,
            error=reason,
        )

    def _build_fallback(
        self,
        prompt: str,
        round_messages: dict[str, list["Message"]],
    ) -> SynthesisReport:
        """Build a fallback report when all JSON parsing fails.

        Collects provider names and response previews without semantic analysis.
        """
        from .message import Message

        all_msgs: list[Message] = []
        for msgs in round_messages.values():
            all_msgs.extend(msgs)

        all_ok = [m for m in all_msgs if not m.error and m.text]
        provider_names = list({m.agent_id or "unknown" for m in all_ok})

        summaries: list[str] = []
        for m in all_ok:
            preview = m.text[:200].replace("\n", " ").strip()
            name = m.agent_id or "unknown"
            model = m.model or "unknown"
            summaries.append(f"- **{name}** ({model}): {preview}...")

        executive_summary = (
            f"Fallback synthesis (JSON parse failed). "
            f"{len(all_ok)} valid responses from {len(provider_names)} models: "
            f"{', '.join(provider_names)}."
        )

        return SynthesisReport(
            executive_summary=executive_summary,
            consensus=[
                SynthesisConsensus(
                    point=f"All models responded to: '{prompt[:80]}...'",
                    agreed_by=provider_names,
                    confidence="low",
                )
            ],
            divergences=[],
            insights=[
                SynthesisInsight(
                    point=f"Response preview from {m.agent_id}: {m.text[:200]}...",
                    provider_name=m.agent_id or "unknown",
                    category="Fallback Synthesis",
                )
                for m in all_ok[:5]
            ],
            judge_model=self.judge_model,
            status=SynthesisStatus.FALLBACK,
            error="JSON parse failed; using fallback synthesis",
        )
