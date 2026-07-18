"""Test Graph V4: NodeSpec, Edge, Graph, GraphExecutor, create_three_round_graph."""

import uuid
import pytest
from conclave.graph import (
    Edge,
    Graph,
    GraphExecutor,
    NodeSpec,
    create_three_round_graph,
)
from conclave.message import ErrorCode, Message


class TestNodeSpec:
    """Tests for NodeSpec dataclass."""

    def test_create_node_spec(self):
        node = NodeSpec(
            id="round1",
            agent_ids=["agent-1", "agent-2"],
            prompt_template="Answer: {{ user_input }}",
            system_prompt="You are helpful.",
            deliberation_type="initial",
        )
        assert node.id == "round1"
        assert node.agent_ids == ["agent-1", "agent-2"]
        assert node.deliberation_type == "initial"

    def test_default_values(self):
        node = NodeSpec(id="test", agent_ids=["a"])
        assert node.prompt_template == "{{ user_input }}"
        assert node.system_prompt is None
        assert node.deliberation_type == "custom"
        assert node.metadata == {}

    def test_empty_id_raises(self):
        with pytest.raises(ValueError, match="NodeSpec.id must not be empty"):
            NodeSpec(id="", agent_ids=["a"])

    def test_empty_agent_ids_raises(self):
        with pytest.raises(ValueError, match="must have at least one agent_id"):
            NodeSpec(id="test", agent_ids=[])


class TestEdge:
    """Tests for Edge dataclass."""

    def test_create_edge(self):
        edge = Edge(from_node="a", to_node="b")
        assert edge.from_node == "a"
        assert edge.to_node == "b"
        assert edge.context_filter is None

    def test_empty_from_node_raises(self):
        with pytest.raises(ValueError, match="non-empty from_node"):
            Edge(from_node="", to_node="b")

    def test_empty_to_node_raises(self):
        with pytest.raises(ValueError, match="non-empty from_node and to_node"):
            Edge(from_node="a", to_node="")

    def test_self_loop_raises(self):
        with pytest.raises(ValueError, match="Self-loop"):
            Edge(from_node="x", to_node="x")

    def test_with_context_filter(self):
        def filt(msgs):
            return msgs[:1]

        edge = Edge(from_node="a", to_node="b", context_filter=filt)
        assert edge.context_filter is not None
        assert edge.context_filter([1, 2, 3]) == [1]


class TestGraph:
    """Tests for Graph DAG validation and operations."""

    def test_create_empty_graph(self):
        graph = Graph()
        graph.validate()
        assert graph.topological_order() == []

    def test_simple_dag(self):
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
                NodeSpec(id="c", agent_ids=["z"]),
            ],
            edges=[
                Edge(from_node="a", to_node="b"),
                Edge(from_node="b", to_node="c"),
            ],
        )
        graph.validate()
        order = graph.topological_order()
        assert order == ["a", "b", "c"]

    def test_dag_with_multiple_upstream(self):
        """b depends on both a1 and a2."""
        graph = Graph(
            nodes=[
                NodeSpec(id="a1", agent_ids=["x"]),
                NodeSpec(id="a2", agent_ids=["y"]),
                NodeSpec(id="b", agent_ids=["z"]),
            ],
            edges=[
                Edge(from_node="a1", to_node="b"),
                Edge(from_node="a2", to_node="b"),
            ],
        )
        graph.validate()
        order = graph.topological_order()
        # a1 and a2 should come before b
        assert order.index("a1") < order.index("b")
        assert order.index("a2") < order.index("b")

    def test_dag_with_diamond(self):
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
                NodeSpec(id="c", agent_ids=["z"]),
                NodeSpec(id="d", agent_ids=["w"]),
            ],
            edges=[
                Edge(from_node="a", to_node="b"),
                Edge(from_node="a", to_node="c"),
                Edge(from_node="b", to_node="d"),
                Edge(from_node="c", to_node="d"),
            ],
        )
        graph.validate()
        order = graph.topological_order()
        assert order[0] == "a"
        assert order[-1] == "d"
        assert set(order) == {"a", "b", "c", "d"}

    def test_cycle_detection(self):
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
            ],
            edges=[
                Edge(from_node="a", to_node="b"),
                Edge(from_node="b", to_node="a"),  # cycle!
            ],
        )
        with pytest.raises(ValueError, match="Cycle detected"):
            graph.validate()

    def test_self_loop_cycle(self):
        """A -> B -> C -> A cycle."""
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
                NodeSpec(id="c", agent_ids=["z"]),
            ],
            edges=[
                Edge(from_node="a", to_node="b"),
                Edge(from_node="b", to_node="c"),
                Edge(from_node="c", to_node="a"),
            ],
        )
        with pytest.raises(ValueError, match="Cycle detected"):
            graph.validate()

    def test_edge_nonexistent_node_raises(self):
        graph = Graph(
            nodes=[NodeSpec(id="a", agent_ids=["x"])],
            edges=[Edge(from_node="a", to_node="nonexistent")],
        )
        with pytest.raises(KeyError, match="'nonexistent' not found"):
            graph.validate()

    def test_topological_order_with_cycle_raises(self):
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
            ],
            edges=[Edge(from_node="a", to_node="b"), Edge(from_node="b", to_node="a")],
        )
        with pytest.raises(ValueError, match="Cycle detected"):
            graph.topological_order()

    def test_get_node(self):
        node = NodeSpec(id="test", agent_ids=["a"])
        graph = Graph(nodes=[node])
        assert graph.get_node("test") is node

    def test_get_node_missing(self):
        graph = Graph(nodes=[NodeSpec(id="a", agent_ids=["x"])])
        with pytest.raises(KeyError, match="not found"):
            graph.get_node("missing")

    def test_get_upstream_downstream(self):
        graph = Graph(
            nodes=[
                NodeSpec(id="a", agent_ids=["x"]),
                NodeSpec(id="b", agent_ids=["y"]),
            ],
            edges=[Edge(from_node="a", to_node="b")],
        )
        assert graph.get_upstream("b") == ["a"]
        assert graph.get_downstream("a") == ["b"]
        assert graph.get_upstream("a") == []

    def test_validate_ok_on_valid_graph(self):
        graph = Graph(
            nodes=[NodeSpec(id="a", agent_ids=["x"]), NodeSpec(id="b", agent_ids=["y"])],
            edges=[Edge(from_node="a", to_node="b")],
        )
        # Should not raise
        graph.validate()


class TestCreateThreeRoundGraph:
    """Tests for the create_three_round_graph() preset."""

    def test_creates_correct_structure(self):
        graph = create_three_round_graph(
            agent_ids=["agent1", "agent2"],
            prompt="{{ user_input }}",
        )
        assert isinstance(graph, Graph)
        node_ids = {n.id for n in graph.nodes}
        assert "round1_initial" in node_ids
        assert "round2_critique" in node_ids
        assert "round3_revise" in node_ids
        # No judge by default
        assert "judge_synthesis" not in node_ids

    def test_creates_with_judge(self):
        graph = create_three_round_graph(
            agent_ids=["agent1", "agent2"],
            judge_agent_id="judge-agent",
        )
        node_ids = {n.id for n in graph.nodes}
        assert "judge_synthesis" in node_ids
        judge_node = graph.get_node("judge_synthesis")
        assert judge_node.agent_ids == ["judge-agent"]

    def test_edges_are_correct(self):
        graph = create_three_round_graph(agent_ids=["a"])
        edge_pairs = {(e.from_node, e.to_node) for e in graph.edges}
        assert ("round1_initial", "round2_critique") in edge_pairs
        assert ("round1_initial", "round3_revise") in edge_pairs
        assert ("round2_critique", "round3_revise") in edge_pairs

    def test_graph_is_valid(self):
        graph = create_three_round_graph(
            agent_ids=["a", "b", "c"],
            judge_agent_id="j",
        )
        graph.validate()  # Should not raise

    def test_node_deliberation_types(self):
        graph = create_three_round_graph(agent_ids=["a"])
        types = {n.id: n.deliberation_type for n in graph.nodes}
        assert types["round1_initial"] == "initial"
        assert types["round2_critique"] == "critique"
        assert types["round3_revise"] == "revise"

    def test_agents_assigned_to_all_rounds(self):
        graph = create_three_round_graph(agent_ids=["a1", "a2"])
        for node in graph.nodes:
            if node.id != "judge_synthesis":
                assert node.agent_ids == ["a1", "a2"]


class TestGraphExecutor:
    """Tests for GraphExecutor execution with mock agents."""

    @pytest.mark.asyncio
    async def test_basic_execution(self, sample_graph, agent_registry):
        executor = GraphExecutor(graph=sample_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="Tell me about AI", role="user")
        result = await executor.run(user_msg)
        assert isinstance(result, dict)
        assert "analyze" in result
        assert "summarize" in result
        assert len(result["analyze"]) == 1
        assert len(result["summarize"]) == 1

    @pytest.mark.asyncio
    async def test_execution_produces_messages(self, sample_graph, agent_registry):
        executor = GraphExecutor(graph=sample_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="test", role="user")
        result = await executor.run(user_msg)
        for messages in result.values():
            for msg in messages:
                assert isinstance(msg, Message)
                assert msg.role == "agent"

    @pytest.mark.asyncio
    async def test_three_round_execution(self, three_round_graph, agent_registry):
        executor = GraphExecutor(graph=three_round_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="What is Python?", role="user")
        result = await executor.run(user_msg)
        # Should have round1, round2, round3, and judge node
        assert "round1_initial" in result
        assert "round2_critique" in result
        assert "round3_revise" in result
        assert "judge_synthesis" in result

    @pytest.mark.asyncio
    async def test_node_level_error_isolation(self, sample_graph, agent_registry, failing_agent):
        """When one agent fails, the error is captured as an Error message, not propagated."""
        # Add failing agent to the first node
        sample_graph.nodes[0].agent_ids.append("failing-agent")
        agent_registry["failing-agent"] = failing_agent

        executor = GraphExecutor(graph=sample_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="test", role="user")
        result = await executor.run(user_msg)
        # analyze node should have 2 messages (1 success + 1 error)
        analyze_msgs = result["analyze"]
        assert len(analyze_msgs) == 2
        has_error = any(m.is_error for m in analyze_msgs)
        has_success = any(not m.is_error for m in analyze_msgs)
        assert has_error
        assert has_success

    @pytest.mark.asyncio
    async def test_raising_agent_isolation(self, sample_graph, agent_registry, raising_agent):
        """When an agent raises, the error is captured, execution continues."""
        sample_graph.nodes[0].agent_ids.append("raising-agent")
        agent_registry["raising-agent"] = raising_agent

        executor = GraphExecutor(graph=sample_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="test", role="user")
        result = await executor.run(user_msg)
        assert "analyze" in result
        assert "summarize" in result  # Second node should still execute

    @pytest.mark.asyncio
    async def test_parallel_wave_execution(self, agent_registry):
        """Two independent nodes should execute in the same wave."""
        graph = Graph(
            nodes=[
                NodeSpec(id="branch_a", agent_ids=["mock-agent"]),
                NodeSpec(id="branch_b", agent_ids=["agent-b"]),
            ],
            edges=[],  # No dependencies between them
        )
        executor = GraphExecutor(graph=graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="test", role="user")
        result = await executor.run(user_msg)
        assert "branch_a" in result
        assert "branch_b" in result
        assert agent_registry["mock-agent"].call_count >= 1
        assert agent_registry["agent-b"].call_count >= 1

    @pytest.mark.asyncio
    async def test_missing_agent_error(self, sample_graph):
        """Node referencing an unregistered agent gets AGENT_NOT_FOUND error."""
        from tests.conftest import MockAgent

        sample_graph.nodes[0].agent_ids = ["nonexistent"]
        executor = GraphExecutor(
            graph=sample_graph,
            agent_registry={"agent-b": MockAgent(agent_id="agent-b")},
        )
        user_msg = Message.text_message(text="test", role="user")
        result = await executor.run(user_msg)
        analyze_msgs = result["analyze"]
        assert len(analyze_msgs) == 1
        assert analyze_msgs[0].is_error
        assert analyze_msgs[0].error.code == ErrorCode.AGENT_NOT_FOUND

    @pytest.mark.asyncio
    async def test_single_node_graph(self, mock_agent):
        graph = Graph(nodes=[NodeSpec(id="only", agent_ids=["mock-agent"])])
        executor = GraphExecutor(
            graph=graph,
            agent_registry={"mock-agent": mock_agent},
        )
        user_msg = Message.text_message(text="hi", role="user")
        result = await executor.run(user_msg)
        assert "only" in result
        assert len(result["only"]) == 1
        assert not result["only"][0].is_error

    @pytest.mark.asyncio
    async def test_agents_receive_context(self, sample_graph, agent_registry):
        executor = GraphExecutor(graph=sample_graph, agent_registry=agent_registry)
        user_msg = Message.text_message(text="context test", role="user")
        await executor.run(user_msg)
        # Second node's agent should have received messages from first node
        agent_b = agent_registry["agent-b"]
        assert agent_b.call_count >= 1
        assert len(agent_b.last_messages) >= 1  # Received some context



