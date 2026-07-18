"""Test Engine V4: DeliberationEngine, create_engine, run(), run_graph(), graph registry."""

import pytest
from conclave.engine import DeliberationEngine, create_engine
from conclave.graph import Graph, NodeSpec, Edge, create_three_round_graph
from conclave.protocol import (
    DeliberationResult,
    DeliberationRound,
    RoundType,
    SynthesisStatus,
)
from conclave.message import Message


class TestCreateEngine:
    """Tests for create_engine factory."""

    def test_create_engine_basic(self, agent_registry):
        engine = create_engine(agents=agent_registry)
        assert isinstance(engine, DeliberationEngine)
        assert engine.agents == agent_registry
        assert len(engine.participant_ids) == 2

    def test_create_engine_with_judge(self, agent_registry):
        engine = create_engine(
            agents=agent_registry,
            judge_agent_id="mock-agent",
        )
        assert engine.judge_agent_id == "mock-agent"
        # judge should be excluded from participants
        assert "mock-agent" not in engine.participant_ids

    def test_create_engine_with_explicit_participants(self, agent_registry):
        engine = create_engine(
            agents=agent_registry,
            participant_agent_ids=["agent-b"],
            judge_agent_id="mock-agent",
        )
        assert engine.participant_ids == ["agent-b"]


class TestDeliberationEngineV3Compat:
    """Tests for V3-compatible run() API."""

    @pytest.mark.asyncio
    async def test_run_one_round(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run("What is AI?", rounds=1)
        assert isinstance(result, DeliberationResult)
        assert result.prompt == "What is AI?"
        assert result.round_count == 1
        assert len(result.rounds) == 1
        assert result.rounds[0].round_type == RoundType.INITIAL

    @pytest.mark.asyncio
    async def test_run_two_rounds(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run("test prompt", rounds=2)
        assert result.round_count == 2
        assert len(result.rounds) == 2

    @pytest.mark.asyncio
    async def test_run_three_rounds(self, agent_registry):
        engine = DeliberationEngine(
            agents=agent_registry,
            judge_agent_id="agent-b",
        )
        result = await engine.run("test", rounds=3)
        assert result.round_count == 3

    @pytest.mark.asyncio
    async def test_run_preserves_prompt(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run("What is 2+2?", rounds=1)
        assert result.prompt == "What is 2+2?"

    @pytest.mark.asyncio
    async def test_run_synthesis_disabled(self, agent_registry):
        engine = DeliberationEngine(
            agents=agent_registry,
            judge_agent_id="agent-b",
        )
        result = await engine.run("test", rounds=3, synthesis_enabled=False)
        assert result.synthesis is None

    @pytest.mark.asyncio
    async def test_run_no_participants(self, mock_agent):
        engine = DeliberationEngine(agents={}, participant_agent_ids=[])
        result = await engine.run("test", rounds=1)
        assert result.total_duration_ms == 0
        assert result.rounds == []

    @pytest.mark.asyncio
    async def test_run_with_round_callback(self, agent_registry):
        callbacks = []

        def cb(round_obj):
            callbacks.append(round_obj)

        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run("test", rounds=2, on_round_callback=cb)
        assert len(callbacks) == 2
        assert isinstance(callbacks[0], DeliberationRound)

    @pytest.mark.asyncio
    async def test_run_tracks_provider_count(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run("test", rounds=1)
        assert result.provider_count == 2  # mock-agent, agent-b


class TestDeliberationEngineV4Api:
    """Tests for V4-native graph execution API."""

    @pytest.mark.asyncio
    async def test_run_graph_basic(self, sample_graph, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run_graph(sample_graph)
        assert isinstance(result, dict)
        assert "analyze" in result
        assert "summarize" in result

    @pytest.mark.asyncio
    async def test_run_graph_with_prompt(self, sample_graph, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = await engine.run_graph_with_prompt(sample_graph, "Custom prompt")
        assert "analyze" in result


class TestGraphRegistry:
    """Tests for load_graph and list_graphs."""

    def test_list_graphs_default(self, mock_agent):
        engine = DeliberationEngine(agents={"mock-agent": mock_agent})
        graphs = engine.list_graphs()
        assert "three_round" in graphs
        assert isinstance(graphs["three_round"], str)

    def test_load_graph_predefined(self, mock_agent, mock_agent_b):
        engine = DeliberationEngine(
            agents={
                "mock-agent": mock_agent,
                "agent-b": mock_agent_b,
            }
        )
        graph = engine.load_graph("three_round")
        assert isinstance(graph, Graph)
        assert len(graph.nodes) >= 3

    def test_load_graph_unknown(self, mock_agent):
        engine = DeliberationEngine(agents={"mock-agent": mock_agent})
        with pytest.raises(ValueError, match="not found"):
            engine.load_graph("nonexistent_graph")

    def test_register_and_load_custom_graph(self, mock_agent):
        engine = DeliberationEngine(agents={"mock-agent": mock_agent})
        custom = Graph(
            nodes=[NodeSpec(id="step1", agent_ids=["mock-agent"])],
            edges=[],
        )
        engine.register_graph("custom_test_graph", custom)
        loaded = engine.load_graph("custom_test_graph")
        assert loaded is custom

    def test_list_graphs_includes_registered(self, mock_agent):
        engine = DeliberationEngine(agents={"mock-agent": mock_agent})
        engine.register_graph("my_graph", Graph(nodes=[], edges=[]))
        graphs = engine.list_graphs()
        assert "my_graph" in graphs
        assert "three_round" in graphs


class TestSyncWrappers:
    """Tests for synchronous run wrappers."""

    def test_run_sync_one_round(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = engine.run_sync("test sync", rounds=1)
        assert isinstance(result, DeliberationResult)
        assert result.prompt == "test sync"

    def test_run_graph_sync(self, sample_graph, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = engine.run_graph_sync(sample_graph, "sync prompt")
        assert "analyze" in result

    def test_run_graph_sync_no_prompt(self, sample_graph, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        result = engine.run_graph_sync(sample_graph)
        assert "analyze" in result


class TestDeliberationEngineEdgeCases:
    """Edge case tests for the engine."""

    def test_participant_ids_default(self, agent_registry):
        engine = DeliberationEngine(agents=agent_registry)
        assert set(engine.participant_ids) == {"mock-agent", "agent-b"}

    def test_participant_ids_exclude_judge(self, agent_registry):
        engine = DeliberationEngine(
            agents=agent_registry,
            judge_agent_id="mock-agent",
        )
        assert "mock-agent" not in engine.participant_ids
        assert "agent-b" in engine.participant_ids

    def test_system_prompts_merge(self, mock_agent):
        custom_prompts = {"round1_initial": "Custom initial prompt"}
        engine = DeliberationEngine(
            agents={"mock-agent": mock_agent},
            system_prompts=custom_prompts,
        )
        assert engine.system_prompts["round1_initial"] == "Custom initial prompt"
        # Default still present
        assert "round2_critique" in engine.system_prompts

    def test_collect_failed(self):
        from conclave.message import ErrorCode
        err_msg = Message.error_message(
            code=ErrorCode.TIMEOUT,
            message="timeout",
            agent_id="fail-1",
        )
        failed = DeliberationEngine._collect_failed({"node1": [err_msg]})
        assert "fail-1" in failed
