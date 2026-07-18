"""Multi-round deliberation engine V4 — DAG-powered, backward-compatible.

V4 architecture:
- Underlying execution: GraphExecutor + create_three_round_graph()
- Backward-compatible API: same DeliberationEngine.run() signature as V3
- New capabilities: run_graph() for custom DAGs, load_graph() from config

Usage (V3-compatible):
    engine = DeliberationEngine(agents={"gpt": gpt_agent, "claude": claude_agent})
    result = await engine.run("What is quantum computing?", rounds=3)

Usage (V4 DAG):
    engine = DeliberationEngine(agents=registry)
    result = await engine.run_graph(custom_graph)
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from .graph import (
    Edge,
    Graph,
    GraphExecutor,
    NodeSpec,
    create_three_round_graph,
)
from .protocol import (
    DeliberationResult,
    DeliberationRound,
    RoundType,
    SynthesisReport,
    SynthesisStatus,
)

if TYPE_CHECKING:
    from .graph import Agent
    from .message import Message

# ── System Prompts (from V3, preserved for backward compat) ─────────

_INITIAL_SYSTEM_PROMPT = (
    "你是一个AI助手，请对用户的问题给出全面、深入的回答。"
    "不要拘泥于格式，重点放在内容质量上。"
)

_CRITIQUE_SYSTEM_PROMPT = (
    "你是一个审议参与者。请仔细阅读其他模型对同一问题的回答，"
    "然后对这些回答进行批判性分析：指出逻辑漏洞、事实错误、"
    "遗漏的重要视角，以及可以改进的地方。保持建设性和客观性。"
)

_REVISE_SYSTEM_PROMPT = (
    "你是一个审议参与者。你已经看过了其他模型的回答和批评意见。"
    "现在请基于这些反馈，对你自己最初的观点进行修正和改进。"
    "你可以坚持原来的观点（如果它被证明是正确的），"
    "也可以吸收他人的合理建议来完善你的答案。"
    "请给出你最终的、经过审议打磨的回答。"
)

# Default system prompts mapping to node IDs in three-round graph
_DEFAULT_SYSTEM_PROMPTS: dict[str, str] = {
    "round1_initial": _INITIAL_SYSTEM_PROMPT,
    "round2_critique": _CRITIQUE_SYSTEM_PROMPT,
    "round3_revise": _REVISE_SYSTEM_PROMPT,
}

# ── Helper: ensure event loop ──────────────────────────────────────


def _get_or_create_loop() -> asyncio.AbstractEventLoop:
    """Get the running loop or create one for the current thread."""
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop


def _run_async(coro: Any) -> Any:
    """Run an async coroutine, handling nested event loops.

    Uses asyncio.run() when no loop is running, otherwise schedules
    on the existing loop.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Already in an async context — need a thread wrapper for blocking calls
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result()


# ── Predefined Graph Registry ──────────────────────────────────────

# Built-in graphs that can be loaded by name
_PREDEFINED_GRAPHS: dict[str, dict[str, Any]] = {
    "three_round": {
        "description": "V3-compatible 3-round deliberation: initial → critique → revise",
        "builder": create_three_round_graph,
    },
}

# ── Engine ─────────────────────────────────────────────────────────


class DeliberationEngine:
    """Multi-round deliberation engine — V4 DAG-powered, V3-compatible API.

    Args:
        agents: Dict mapping agent_id → Agent instance. All available agents.
        participant_agent_ids: Optional list of agent_ids to use as participants
                               in deliberation rounds. Defaults to all agents except
                               the judge.
        judge_agent_id: Optional agent_id to use for synthesis judging.
                        If None, synthesis is disabled.
        system_prompts: Optional dict mapping node_id → system_prompt override.
        config: Optional config object (for max_workers, etc.).
    """

    def __init__(
        self,
        agents: dict[str, "Agent"],
        participant_agent_ids: Optional[list[str]] = None,
        judge_agent_id: Optional[str] = None,
        system_prompts: Optional[dict[str, str]] = None,
        config: Any = None,
    ):
        self.agents = agents
        self.judge_agent_id = judge_agent_id

        # Participants are all agents minus the judge (if judge specified)
        if participant_agent_ids is not None:
            self.participant_ids = participant_agent_ids
        elif judge_agent_id:
            self.participant_ids = [aid for aid in agents if aid != judge_agent_id]
        else:
            self.participant_ids = list(agents.keys())

        self.system_prompts = {**_DEFAULT_SYSTEM_PROMPTS, **(system_prompts or {})}
        self.config = config

        # Synthesizer is lazy-initialized
        self._synthesizer: Optional["Synthesizer"] = None

        # Custom graph registry (user-loaded)
        self._graph_registry: dict[str, Graph] = {}

    # ── Public API: V3-compatible run ──────────────────────────────

    async def run(
        self,
        prompt: str,
        rounds: int = 1,
        timeout: int = 180,
        max_cost: float = 0.0,
        synthesis_enabled: bool = True,
        on_round_callback: Optional["callable"] = None,
        stream_callback: Optional["callable"] = None,
    ) -> DeliberationResult:
        """Run multi-round deliberation (V3-compatible async API).

        This is the main entry point. It internally:
        1. Builds a three-round graph via ``create_three_round_graph()``
        2. Executes it via ``GraphExecutor``
        3. Converts graph outputs to V3-compatible ``DeliberationResult``

        Args:
            prompt: The user's question or prompt.
            rounds: Number of deliberation rounds (1-3). Default 1.
            timeout: Per-round timeout in seconds (respected via asyncio).
            max_cost: Maximum cost in USD (placeholder, not yet enforced).
            synthesis_enabled: Whether to run synthesis after deliberation.
            on_round_callback: Called after each round with ``DeliberationRound``.
            stream_callback: Called with ``(agent_id, text_chunk)`` during streaming.

        Returns:
            DeliberationResult with all rounds and optional synthesis report.
        """
        t_start = time.monotonic()
        rounds = max(1, min(rounds, 3))

        # 1. Build the three-round graph
        if not self.participant_ids:
            return DeliberationResult(
                prompt=prompt,
                total_duration_ms=0,
                failed_providers=[],
            )

        # Determine if we need a judge
        judge_id = self.judge_agent_id if synthesis_enabled and rounds >= 3 else None

        graph = create_three_round_graph(
            agent_ids=self.participant_ids,
            prompt=f"{{{{ user_input }}}}",
            judge_agent_id=judge_id,
        )

        # Apply custom system prompts to graph nodes
        graph = self._apply_system_prompts(graph)

        # 2. Execute the graph
        from .message import Message

        user_msg = Message.text_message(text=prompt, role="user")
        executor = GraphExecutor(graph=graph, agent_registry=self.agents)

        try:
            node_outputs = await asyncio.wait_for(
                executor.run(user_msg),
                timeout=timeout * max(rounds, 1) + 30,
            )
        except asyncio.TimeoutError:
            return DeliberationResult(
                prompt=prompt,
                total_duration_ms=int((time.monotonic() - t_start) * 1000),
                failed_providers=self.participant_ids,
            )

        # 3. Convert graph outputs → V3-compatible rounds
        all_rounds = self._graph_outputs_to_rounds(node_outputs, rounds)
        failed = self._collect_failed(node_outputs)

        # Fire round callbacks
        if on_round_callback:
            for rnd in all_rounds:
                try:
                    on_round_callback(rnd)
                except Exception:
                    pass

        # 4. Synthesize
        synthesis: Optional[SynthesisReport] = None
        if synthesis_enabled and rounds >= 3 and self.judge_agent_id:
            synthesis = await self._synthesize(prompt, node_outputs)

        total_ms = int((time.monotonic() - t_start) * 1000)

        return DeliberationResult(
            prompt=prompt,
            rounds=all_rounds,
            synthesis=synthesis,
            total_duration_ms=total_ms,
            total_cost_usd=max_cost if max_cost > 0 else 0.0,
            provider_count=len(self.participant_ids),
            round_count=len(all_rounds),
            failed_providers=sorted(failed),
        )

    # ── Public API: V4 graph execution ─────────────────────────────

    async def run_graph(self, graph: Graph) -> dict[str, list["Message"]]:
        """Execute a custom deliberation DAG directly.

        This is the V4-native API — bypasses the V3 compatibility layer.

        Args:
            graph: A validated Graph object.

        Returns:
            Dict mapping node_id → list[Message], same as GraphExecutor.run().
        """
        executor = GraphExecutor(graph=graph, agent_registry=self.agents)
        # We need a user message to start; use an empty one if not provided
        from .message import Message

        user_msg = Message.text_message(
            text="", role="user", metadata={"graph_execution": True}
        )
        return await executor.run(user_msg)

    async def run_graph_with_prompt(
        self, graph: Graph, prompt: str
    ) -> dict[str, list["Message"]]:
        """Execute a custom graph with a specific user prompt.

        Args:
            graph: A validated Graph object.
            prompt: The user message text.

        Returns:
            Dict mapping node_id → list[Message].
        """
        from .message import Message

        user_msg = Message.text_message(text=prompt, role="user")
        executor = GraphExecutor(graph=graph, agent_registry=self.agents)
        return await executor.run(user_msg)

    # ── Synchronous Wrappers ───────────────────────────────────────

    def run_sync(self, prompt: str, rounds: int = 1, **kwargs: Any) -> DeliberationResult:
        """Synchronous wrapper around ``run()``.

        For use in non-async code. Internally calls ``asyncio.run()``.
        """
        return _run_async(self.run(prompt, rounds=rounds, **kwargs))

    def run_graph_sync(
        self, graph: Graph, prompt: str = ""
    ) -> dict[str, list["Message"]]:
        """Synchronous wrapper around ``run_graph_with_prompt()``."""
        if prompt:
            return _run_async(self.run_graph_with_prompt(graph, prompt))
        return _run_async(self.run_graph(graph))

    # ── Graph Registry ─────────────────────────────────────────────

    def register_graph(self, name: str, graph: Graph) -> None:
        """Register a custom graph by name for later loading.

        Args:
            name: Unique name for the graph.
            graph: A validated Graph object.
        """
        self._graph_registry[name] = graph

    def load_graph(self, name: str) -> Graph:
        """Load a graph by name.

        Checks the user registry first, then predefined graphs.

        Args:
            name: Graph name (e.g., "three_round", or a user-registered name).

        Returns:
            A validated Graph object.

        Raises:
            ValueError: If the graph name is not found.
        """
        # 1. User-registered graphs
        if name in self._graph_registry:
            return self._graph_registry[name]

        # 2. Predefined graphs
        if name in _PREDEFINED_GRAPHS:
            entry = _PREDEFINED_GRAPHS[name]
            builder = entry["builder"]
            graph = builder(agent_ids=self.participant_ids)
            return graph

        raise ValueError(
            f"Graph '{name}' not found. Available predefined: "
            f"{list(_PREDEFINED_GRAPHS.keys())}. "
            f"Registered: {list(self._graph_registry.keys())}."
        )

    def list_graphs(self) -> dict[str, str]:
        """List all available graphs with descriptions.

        Returns:
            Dict of graph_name → description.
        """
        result: dict[str, str] = {}
        for name, entry in _PREDEFINED_GRAPHS.items():
            result[name] = entry["description"]
        for name in self._graph_registry:
            result[name] = f"User-registered graph: {name}"
        return result

    # ── Internal: Conversion Helpers ───────────────────────────────

    def _apply_system_prompts(self, graph: Graph) -> Graph:
        """Apply custom system prompts to graph nodes."""
        for node in graph.nodes:
            if node.id in self.system_prompts:
                node.system_prompt = self.system_prompts[node.id]
        return graph

    @staticmethod
    def _graph_outputs_to_rounds(
        node_outputs: dict[str, list["Message"]],
        max_rounds: int,
    ) -> list[DeliberationRound]:
        """Convert GraphExecutor output to V3-compatible DeliberationRound list.

        Maps graph node IDs to round types:
        - round1_initial → Round 1 (INITIAL)
        - round2_critique → Round 2 (CRITIQUE)
        - round3_revise → Round 3 (REVISE)
        - judge_synthesis → excluded (handled separately by Synthesizer)
        """
        node_to_round: dict[str, tuple[int, RoundType]] = {
            "round1_initial": (1, RoundType.INITIAL),
            "round2_critique": (2, RoundType.CRITIQUE),
            "round3_revise": (3, RoundType.REVISE),
        }

        rounds_map: dict[int, list["Message"]] = {}

        for node_id, messages in node_outputs.items():
            if node_id in node_to_round:
                rnum, _ = node_to_round[node_id]
                rounds_map.setdefault(rnum, []).extend(messages)
            elif node_id == "judge_synthesis":
                continue  # Handled by synthesizer
            else:
                # Unknown node — put in a generic round
                rounds_map.setdefault(99, []).extend(messages)

        result: list[DeliberationRound] = []
        for rnum in sorted(rounds_map.keys()):
            if rnum > max_rounds or rnum == 99:
                continue
            rtype = {1: RoundType.INITIAL, 2: RoundType.CRITIQUE, 3: RoundType.REVISE}.get(
                rnum, RoundType.INITIAL
            )
            round_obj = DeliberationRound.from_node_outputs(
                round_num=rnum,
                round_type=rtype,
                messages=rounds_map[rnum],
            )
            result.append(round_obj)

        return result

    @staticmethod
    def _collect_failed(node_outputs: dict[str, list["Message"]]) -> set[str]:
        """Collect agent IDs that produced errors."""
        failed: set[str] = set()
        for messages in node_outputs.values():
            for msg in messages:
                if msg.error and msg.agent_id:
                    failed.add(msg.agent_id)
        return failed

    async def _synthesize(
        self,
        prompt: str,
        node_outputs: dict[str, list["Message"]],
    ) -> SynthesisReport:
        """Run the Synthesizer on graph outputs."""
        if self._synthesizer is None:
            from .synthesizer import Synthesizer

            judge_agent = self.agents.get(self.judge_agent_id or "")
            if judge_agent is None:
                return SynthesisReport(
                    executive_summary="Judge agent not available for synthesis.",
                    status=SynthesisStatus.EMPTY,
                    error="Judge agent not found",
                )
            self._synthesizer = Synthesizer(judge_agent=judge_agent)

        try:
            return await self._synthesizer.synthesize(prompt, node_outputs)
        except Exception as e:
            return SynthesisReport(
                executive_summary=f"Synthesis failed: {e}",
                status=SynthesisStatus.EMPTY,
                error=str(e),
            )


# ── Convenience Factory ────────────────────────────────────────────


def create_engine(
    agents: dict[str, "Agent"],
    participant_agent_ids: Optional[list[str]] = None,
    judge_agent_id: Optional[str] = None,
    **kwargs: Any,
) -> DeliberationEngine:
    """Create a DeliberationEngine with sensible defaults.

    Args:
        agents: Dict of agent_id → Agent.
        participant_agent_ids: Optional list of agent IDs for deliberation rounds.
        judge_agent_id: Optional judge agent ID for synthesis.
        **kwargs: Passed to DeliberationEngine.

    Returns:
        Configured DeliberationEngine instance.
    """
    return DeliberationEngine(
        agents=agents,
        participant_agent_ids=participant_agent_ids,
        judge_agent_id=judge_agent_id,
        **kwargs,
    )
