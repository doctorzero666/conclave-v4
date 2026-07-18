"""DeliberationGraph — DAG-based multi-agent deliberation orchestration.

Replaces V3's hardcoded 3-round pipeline with a declarative graph architecture:
- NodeSpec: defines what agents do at each graph node
- Edge: connects nodes with optional context filtering
- Graph: validates topology (cycle detection, type checking)
- GraphExecutor: topological sort → asyncio parallel execution
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from conclave.message import ContentBlock, ErrorCode, ErrorInfo, Message


# ── Agent Protocol (abstract interface) ───────────────────────────


class Agent(Protocol):
    """Protocol that any agent must satisfy to participate in a graph.

    This is a structural protocol — any object with these methods works.
    """

    agent_id: str

    async def respond(self, messages: list[Message], system_prompt: Optional[str] = None) -> Message:
        """Process conversation history and return a response message."""
        ...


# ── NodeSpec ───────────────────────────────────────────────────────


@dataclass
class NodeSpec:
    """Specification for a single node in the deliberation graph.

    Attributes:
        id: Unique node identifier within the graph.
        agent_ids: Agents assigned to this node. All agents at a node
                   process the same input in parallel.
        prompt_template: Jinja2 template for constructing the prompt.
                         Variables come from upstream node outputs.
        system_prompt: Optional system prompt for all agents at this node.
        deliberation_type: Semantic tag for the node's purpose
                          ("initial", "critique", "revise", "synthesize", "custom").
        metadata: Arbitrary key-value metadata.
    """

    id: str
    agent_ids: list[str]
    prompt_template: str = "{{ user_input }}"
    system_prompt: Optional[str] = None
    deliberation_type: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("NodeSpec.id must not be empty")
        if not self.agent_ids:
            raise ValueError(f"NodeSpec '{self.id}' must have at least one agent_id")


# ── Edge ───────────────────────────────────────────────────────────


@dataclass
class Edge:
    """Directed edge connecting two nodes in the deliberation graph.

    Attributes:
        from_node: Source node ID.
        to_node: Target node ID.
        context_filter: Optional callable that filters upstream messages
                        before passing them as context. Signature:
                        (messages: list[Message]) -> list[Message]
    """

    from_node: str
    to_node: str
    context_filter: Optional[Callable[[list[Message]], list[Message]]] = None

    def __post_init__(self) -> None:
        if not self.from_node or not self.to_node:
            raise ValueError("Edge must have non-empty from_node and to_node")
        if self.from_node == self.to_node:
            raise ValueError(f"Self-loop edge not allowed: {self.from_node} -> {self.to_node}")


# ── Graph ──────────────────────────────────────────────────────────


@dataclass
class Graph:
    """A directed acyclic graph of agent deliberation steps.

    Usage:
        graph = Graph(nodes=[...], edges=[...])
        graph.validate()  # raises on cycles or type errors
    """

    nodes: list[NodeSpec] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._node_map: dict[str, NodeSpec] = {}
        self._adj: dict[str, list[str]] = defaultdict(list)
        self._in_degree: dict[str, int] = defaultdict(int)
        self._build_index()

    def _build_index(self) -> None:
        """Build internal lookup structures."""
        self._node_map = {n.id: n for n in self.nodes}
        self._adj = defaultdict(list)
        self._in_degree = defaultdict(int)

        for node in self.nodes:
            self._in_degree.setdefault(node.id, 0)

        for edge in self.edges:
            self._adj[edge.from_node].append(edge.to_node)
            self._in_degree[edge.to_node] = self._in_degree.get(edge.to_node, 0) + 1

    def get_node(self, node_id: str) -> NodeSpec:
        """Get a node by ID."""
        if node_id not in self._node_map:
            raise KeyError(f"Node '{node_id}' not found in graph")
        return self._node_map[node_id]

    def get_upstream(self, node_id: str) -> list[str]:
        """Get IDs of nodes that feed into this node."""
        return [e.from_node for e in self.edges if e.to_node == node_id]

    def get_downstream(self, node_id: str) -> list[str]:
        """Get IDs of nodes this node feeds into."""
        return self._adj.get(node_id, [])

    def validate(self) -> None:
        """Validate graph structure.

        Raises:
            ValueError: if cycles are detected.
            KeyError: if an edge references a nonexistent node.
        """
        # Check all edge endpoints exist
        all_ids = set(self._node_map.keys())
        for edge in self.edges:
            if edge.from_node not in all_ids:
                raise KeyError(
                    f"Edge from_node '{edge.from_node}' not found in graph nodes. "
                    f"Available: {sorted(all_ids)}"
                )
            if edge.to_node not in all_ids:
                raise KeyError(
                    f"Edge to_node '{edge.to_node}' not found in graph nodes. "
                    f"Available: {sorted(all_ids)}"
                )

        # Cycle detection via Kahn's algorithm (topological sort)
        in_degree = dict(self._in_degree)
        queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        visited_count = 0

        while queue:
            node_id = queue.popleft()
            visited_count += 1
            for neighbor in self._adj.get(node_id, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if visited_count != len(self._node_map):
            # Find the cycle participants for a helpful error message
            remaining = [nid for nid, deg in in_degree.items() if deg > 0]
            raise ValueError(
                f"Cycle detected in graph! Nodes involved: {remaining}. "
                f"Visited {visited_count}/{len(self._node_map)} nodes."
            )

    def topological_order(self) -> list[str]:
        """Return node IDs in topological order.

        Raises:
            ValueError: if graph contains cycles.
        """
        in_degree = dict(self._in_degree)
        queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[str] = []

        while queue:
            node_id = queue.popleft()
            order.append(node_id)
            for neighbor in self._adj.get(node_id, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != len(self._node_map):
            remaining = [nid for nid, deg in in_degree.items() if deg > 0]
            raise ValueError(
                f"Cycle detected — cannot produce topological order. "
                f"Nodes in cycle: {remaining}"
            )

        return order


# ── GraphExecutor ──────────────────────────────────────────────────


@dataclass
class GraphExecutor:
    """Executes a DeliberationGraph using asyncio for parallel node evaluation.

    Execution strategy:
    1. Validate the graph
    2. Topological sort to determine node execution order
    3. For each "wave" of nodes with no remaining dependencies:
       - Execute all agents at those nodes in parallel (asyncio.gather)
       - Collect results, isolate failures
    4. Pass results downstream as conversation context

    Usage:
        executor = GraphExecutor(graph, agent_registry={"claude": claude_agent, ...})
        result = await executor.run(Message.text_message("What is quantum computing?"))
    """

    graph: Graph
    agent_registry: dict[str, Agent] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.graph.validate()

    async def run(self, user_message: Message) -> dict[str, list[Message]]:
        """Execute the full deliberation graph.

        Args:
            user_message: The initial user message that triggers the graph.

        Returns:
            Dict mapping node_id -> list of agent response messages.
        """
        order = self.graph.topological_order()
        # node_outputs[node_id] = list of messages produced at that node
        node_outputs: dict[str, list[Message]] = {}
        # Track the user message as "input" for root nodes
        node_outputs["__user__"] = [user_message]

        # Process nodes in topological waves
        processed = 0
        while processed < len(order):
            # Find nodes whose upstream dependencies are all processed
            ready: list[str] = []
            for node_id in order:
                if node_id in node_outputs:
                    continue  # already processed
                upstream = self.graph.get_upstream(node_id)
                if all(u in node_outputs for u in upstream):
                    ready.append(node_id)

            if not ready:
                # Should not happen if validate() passed
                raise RuntimeError(
                    f"Deadlock: no ready nodes but {len(order) - processed} remaining. "
                    f"Remaining: {[n for n in order if n not in node_outputs]}"
                )

            # Execute all ready nodes in parallel
            results = await asyncio.gather(
                *(self._execute_node(node_id, node_outputs) for node_id in ready),
                return_exceptions=True,
            )

            for node_id, result in zip(ready, results):
                if isinstance(result, Exception):
                    # Node-level failure isolation: capture as error messages
                    node = self.graph.get_node(node_id)
                    error_msgs = [
                        Message.error_message(
                            code=ErrorCode.NODE_FAILURE,
                            message=f"Node '{node_id}' failed: {result}",
                            retryable=False,
                            agent_id=aid,
                            parent_id=user_message.id,
                        )
                        for aid in node.agent_ids
                    ]
                    node_outputs[node_id] = error_msgs
                else:
                    node_outputs[node_id] = result

            processed += len(ready)

        # Return only node outputs (exclude __user__)
        return {k: v for k, v in node_outputs.items() if k != "__user__"}

    async def _execute_node(
        self,
        node_id: str,
        node_outputs: dict[str, list[Message]],
    ) -> list[Message]:
        """Execute all agents at a single node in parallel.

        Each agent at the node receives:
        - The upstream messages as conversation context
        - The node's system_prompt
        - The prompt template rendered with upstream output variables
        """
        node = self.graph.get_node(node_id)

        # Collect upstream context
        upstream_messages = self._collect_upstream(node_id, node_outputs)

        # Render prompt template with available variables
        prompt_text = self._render_prompt(node, node_outputs)

        # Execute all agents at this node in parallel
        agent_tasks = []
        for agent_id in node.agent_ids:
            agent = self.agent_registry.get(agent_id)
            if agent is None:
                # Agent not registered — produce error message
                agent_tasks.append(self._make_agent_error(node, agent_id, "not registered"))
            else:
                agent_tasks.append(
                    self._invoke_agent(agent, node, upstream_messages, prompt_text)
                )

        results = await asyncio.gather(*agent_tasks, return_exceptions=True)

        messages: list[Message] = []
        for agent_id, result in zip(node.agent_ids, results):
            if isinstance(result, Exception):
                messages.append(
                    Message.error_message(
                        code=ErrorCode.NODE_FAILURE,
                        message=f"Agent '{agent_id}' at node '{node_id}': {result}",
                        retryable=True,
                        agent_id=agent_id,
                    )
                )
            elif isinstance(result, Message):
                messages.append(result)
            else:
                messages.append(
                    Message.error_message(
                        code=ErrorCode.UNKNOWN,
                        message=f"Unexpected result type from agent '{agent_id}': {type(result)}",
                        agent_id=agent_id,
                    )
                )

        return messages

    async def _invoke_agent(
        self,
        agent: Agent,
        node: NodeSpec,
        upstream_messages: list[Message],
        prompt_text: str,
    ) -> Message:
        """Invoke a single agent with the constructed context."""
        # Build the conversation: system + upstream messages + current prompt
        conversation: list[Message] = list(upstream_messages)

        # Add the current prompt as a user message
        prompt_msg = Message.text_message(
            text=prompt_text,
            role="user",
            agent_id=node.id,
        )
        conversation.append(prompt_msg)

        try:
            response = await agent.respond(conversation, system_prompt=node.system_prompt)
            # Ensure parent_id is set for traceability
            if response.parent_id is None and upstream_messages:
                response.parent_id = upstream_messages[-1].id
            if response.agent_id is None:
                response.agent_id = agent.agent_id
            return response
        except Exception as e:
            return Message.error_message(
                code=ErrorCode.NODE_FAILURE,
                message=str(e),
                retryable=True,
                agent_id=agent.agent_id,
            )

    def _collect_upstream(
        self,
        node_id: str,
        node_outputs: dict[str, list[Message]],
    ) -> list[Message]:
        """Collect all messages from upstream nodes, respecting edge filters."""
        upstream_ids = self.graph.get_upstream(node_id)

        # Also include user message for root nodes
        if not upstream_ids and "__user__" in node_outputs:
            return list(node_outputs["__user__"])

        messages: list[Message] = []
        for edge in self.graph.edges:
            if edge.to_node != node_id:
                continue
            upstream_msgs = node_outputs.get(edge.from_node, [])
            if edge.context_filter is not None:
                upstream_msgs = edge.context_filter(upstream_msgs)
            messages.extend(upstream_msgs)

        # Add user message at the beginning if it exists
        if "__user__" in node_outputs:
            messages = node_outputs["__user__"] + messages

        return messages

    def _render_prompt(
        self,
        node: NodeSpec,
        node_outputs: dict[str, list[Message]],
    ) -> str:
        """Render the node's prompt template with available variables.

        Available template variables:
        - {{ user_input }}: the original user message text
        - {{ node_id }}: text from all messages at that node
        """
        # Build template context
        context: dict[str, str] = {}

        # User input
        if "__user__" in node_outputs:
            user_msgs = node_outputs["__user__"]
            context["user_input"] = "\n".join(m.text for m in user_msgs)

        # Each upstream node's output as a variable
        for nid, msgs in node_outputs.items():
            if nid == "__user__":
                continue
            context[nid] = "\n\n---\n\n".join(m.text for m in msgs if m.text)

        try:
            from jinja2 import Template

            tmpl = Template(node.prompt_template)
            return tmpl.render(**context)
        except ImportError:
            # Fallback: simple string formatting without jinja2
            result = node.prompt_template
            for key, value in context.items():
                result = result.replace(f"{{{{ {key} }}}}", value)
            return result

    @staticmethod
    async def _make_agent_error(node: NodeSpec, agent_id: str, reason: str) -> Message:
        """Create an error message for a missing agent."""
        return Message.error_message(
            code=ErrorCode.AGENT_NOT_FOUND,
            message=f"Agent '{agent_id}' {reason} for node '{node.id}'",
            retryable=False,
            agent_id=agent_id,
        )


# ── Preset Graphs ──────────────────────────────────────────────────


def create_three_round_graph(
    agent_ids: list[str],
    prompt: str = "{{ user_input }}",
    judge_agent_id: Optional[str] = None,
) -> Graph:
    """Create a V3-compatible 3-round deliberation DAG.

    Generates a graph equivalent to V3's DeliberationEngine.run(rounds=3):
    - Round 1 (INITIAL): All agents answer independently
    - Round 2 (CRITIQUE): All agents critique others' answers
    - Round 3 (REVISE): All agents revise based on feedback

    Args:
        agent_ids: List of agent IDs participating in all 3 rounds.
        prompt: Jinja2 template for the initial prompt.
        judge_agent_id: Optional judge agent for synthesis. If not provided,
                       no judge node is added.

    Returns:
        A validated Graph ready for execution.
    """
    nodes: list[NodeSpec] = [
        NodeSpec(
            id="round1_initial",
            agent_ids=agent_ids,
            prompt_template=prompt,
            system_prompt=(
                "你是一个AI助手，请对用户的问题给出全面、深入的回答。"
                "不要拘泥于格式，重点放在内容质量上。"
            ),
            deliberation_type="initial",
        ),
        NodeSpec(
            id="round2_critique",
            agent_ids=agent_ids,
            prompt_template=(
                "原始问题：\n{{ user_input }}\n\n"
                "其他模型的回答：\n{{ round1_initial }}\n\n"
                "请对这些回答进行批判性分析：指出逻辑漏洞、事实错误、"
                "遗漏的重要视角，以及可以改进的地方。保持建设性和客观性。"
            ),
            system_prompt="你是一个审议参与者。请基于其他模型的回答进行批判性分析。",
            deliberation_type="critique",
        ),
        NodeSpec(
            id="round3_revise",
            agent_ids=agent_ids,
            prompt_template=(
                "原始问题：\n{{ user_input }}\n\n"
                "第一轮回答（你的初始观点）：\n{{ round1_initial }}\n\n"
                "第二轮批评：\n{{ round2_critique }}\n\n"
                "请基于以上反馈，对你最初的观点进行修正和改进。"
                "你可以坚持原来的观点（如果它被证明是正确的），"
                "也可以吸收他人的合理建议来完善你的答案。"
                "请给出你最终的、经过审议打磨的回答。"
            ),
            system_prompt="你是一个审议参与者。基于反馈修正和改进你的回答。",
            deliberation_type="revise",
        ),
    ]

    edges: list[Edge] = [
        Edge(from_node="round1_initial", to_node="round2_critique"),
        Edge(from_node="round1_initial", to_node="round3_revise"),
        Edge(from_node="round2_critique", to_node="round3_revise"),
    ]

    if judge_agent_id:
        nodes.append(
            NodeSpec(
                id="judge_synthesis",
                agent_ids=[judge_agent_id],
                prompt_template=(
                    "你是一个审议裁判。请分析以下多轮审议结果，生成结构化合成报告。\n\n"
                    "## 原始问题\n{{ user_input }}\n\n"
                    "## 第一轮回答\n{{ round1_initial }}\n\n"
                    "## 第二轮批评\n{{ round2_critique }}\n\n"
                    "## 第三轮修订\n{{ round3_revise }}\n\n"
                    "请总结共识点、分歧点和独特洞察。"
                ),
                system_prompt="你是一个审议裁判，负责分析和合成多模型讨论结果。",
                deliberation_type="synthesize",
            )
        )
        edges.append(Edge(from_node="round3_revise", to_node="judge_synthesis"))

    graph = Graph(nodes=nodes, edges=edges)
    graph.validate()
    return graph
