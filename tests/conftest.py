"""Test fixtures for conclave V4 — shared test infrastructure."""

import sys
import os
import uuid
import pytest

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conclave.message import ContentBlock, ErrorCode, ErrorInfo, Message
from conclave.graph import Edge, Graph, NodeSpec, create_three_round_graph


# ── Mock Agent (implements the Agent Protocol from conclave.graph) ───

class MockAgent:
    """A simple mock agent that satisfies the Agent Protocol.

    Implements:
    - agent_id: str
    - respond(messages, system_prompt) -> Message
    """

    def __init__(
        self,
        agent_id: str = "mock-agent",
        model: str = "mock-model",
        response_text: str = "Mock response",
    ):
        self.agent_id = agent_id
        self.model = model
        self._response_text = response_text
        self.call_count = 0
        self.last_messages = []
        self.last_system_prompt = None

    async def respond(self, messages, system_prompt=None):
        self.call_count += 1
        self.last_messages = list(messages) if messages else []
        self.last_system_prompt = system_prompt
        return Message.text_message(
            text=self._response_text,
            role="agent",
            agent_id=self.agent_id,
            model=self.model,
        )

    async def capabilities(self):
        from conclave.providers.base import AgentCapabilities
        return AgentCapabilities(
            supports_streaming=False,
            supports_images=False,
            models=[self.model],
        )


class FailingMockAgent:
    """A mock agent that always returns an error."""

    def __init__(self, agent_id: str = "failing-agent", model: str = "fail-model"):
        self.agent_id = agent_id
        self.model = model
        self.call_count = 0

    async def respond(self, messages, system_prompt=None):
        self.call_count += 1
        return Message.error_message(
            code=ErrorCode.NODE_FAILURE,
            message=f"Agent '{self.agent_id}' intentionally failed",
            retryable=False,
            agent_id=self.agent_id,
        )


class RaisingMockAgent:
    """A mock agent that raises an exception."""

    def __init__(self, agent_id: str = "raising-agent", model: str = "raise-model"):
        self.agent_id = agent_id
        self.model = model
        self.call_count = 0

    async def respond(self, messages, system_prompt=None):
        self.call_count += 1
        raise RuntimeError(f"Agent '{self.agent_id}' raised an exception")


# ── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def mock_agent():
    """Return a working MockAgent instance."""
    return MockAgent(agent_id="mock-agent", model="mock-model")


@pytest.fixture
def mock_agent_b():
    """Return a second MockAgent with different responses."""
    return MockAgent(
        agent_id="agent-b",
        model="model-b",
        response_text="Response from agent B",
    )


@pytest.fixture
def failing_agent():
    """Return a FailingMockAgent instance."""
    return FailingMockAgent(agent_id="failing-agent")


@pytest.fixture
def raising_agent():
    """Return a RaisingMockAgent instance."""
    return RaisingMockAgent(agent_id="raising-agent")


@pytest.fixture
def agent_registry(mock_agent, mock_agent_b):
    """Return a dict of agent_id -> Agent for use in GraphExecutor / Engine."""
    return {
        mock_agent.agent_id: mock_agent,
        mock_agent_b.agent_id: mock_agent_b,
    }


@pytest.fixture
def sample_messages():
    """Return a list of sample V4 Messages for conversation testing."""
    parent_id = uuid.uuid4()
    return [
        Message.text_message(text="What is quantum computing?", role="user"),
        Message.text_message(
            text="Quantum computing uses qubits for parallel computation.",
            role="agent",
            agent_id="agent-b",
            model="model-b",
            parent_id=parent_id,
        ),
    ]


@pytest.fixture
def sample_graph():
    """Return a simple 2-node DAG for testing."""
    return Graph(
        nodes=[
            NodeSpec(
                id="analyze",
                agent_ids=["mock-agent"],
                prompt_template="Analyze: {{ user_input }}",
                deliberation_type="initial",
            ),
            NodeSpec(
                id="summarize",
                agent_ids=["agent-b"],
                prompt_template="Summarize: {{ analyze }}",
                deliberation_type="custom",
            ),
        ],
        edges=[
            Edge(from_node="analyze", to_node="summarize"),
        ],
    )


@pytest.fixture
def three_round_graph():
    """Return a V3-compatible 3-round deliberation graph."""
    return create_three_round_graph(
        agent_ids=["mock-agent", "agent-b"],
        prompt="{{ user_input }}",
        judge_agent_id="mock-agent",
    )
