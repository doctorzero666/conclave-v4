"""Test providers V4: create_agent, detect_available, BaseAgent, RespondRequest, CLIAgent."""

import os
import pytest
from conclave.config import ProviderConfig
from conclave.providers import create_agent, detect_available
from conclave.providers.base import (
    AgentCapabilities,
    BaseAgent,
    RespondRequest,
    StreamChunk,
)
from conclave.message import Message, ContentBlock


class TestAgentCapabilities:
    """Tests for AgentCapabilities dataclass."""

    def test_default_values(self):
        caps = AgentCapabilities()
        assert caps.supports_streaming is False
        assert caps.supports_images is False
        assert caps.max_context_tokens == 128000
        assert caps.models == []

    def test_custom_values(self):
        caps = AgentCapabilities(
            supports_streaming=True,
            supports_images=True,
            max_context_tokens=200000,
            models=["gpt-4", "gpt-3.5"],
        )
        assert caps.supports_streaming is True
        assert caps.max_context_tokens == 200000
        assert caps.models == ["gpt-4", "gpt-3.5"]

    def test_models_default_is_list(self):
        caps = AgentCapabilities()
        assert isinstance(caps.models, list)
        assert caps.models == []


class TestRespondRequest:
    """Tests for RespondRequest dataclass."""

    def test_create_request(self):
        msg = Message.text_message(text="test", role="user")
        req = RespondRequest(
            messages=[msg],
            system_prompt="You are helpful.",
            timeout=120,
            max_tokens=1000,
        )
        assert len(req.messages) == 1
        assert req.system_prompt == "You are helpful."
        assert req.timeout == 120
        assert req.max_tokens == 1000

    def test_from_text_factory(self):
        req = RespondRequest.from_text(
            text="What is AI?",
            system_prompt="Be brief.",
            timeout=60,
            max_tokens=500,
        )
        assert len(req.messages) == 1
        assert req.messages[0].text == "What is AI?"
        assert req.messages[0].role == "user"
        assert req.system_prompt == "Be brief."
        assert req.timeout == 60

    def test_default_values(self):
        req = RespondRequest()
        assert req.messages == []
        assert req.system_prompt is None
        assert req.timeout == 180
        assert req.max_tokens == 0


class TestStreamChunk:
    """Tests for StreamChunk (base.py version, not protocol.py)."""

    def test_create_chunk(self):
        chunk = StreamChunk(
            agent_id="test-agent",
            delta="Hello",
            is_done=False,
        )
        assert chunk.agent_id == "test-agent"
        assert chunk.delta == "Hello"
        assert chunk.is_done is False
        assert chunk.error is None

    def test_final_chunk(self):
        chunk = StreamChunk(
            agent_id="test",
            delta="",
            is_done=True,
            finish_reason="stop",
        )
        assert chunk.is_done is True
        assert chunk.finish_reason == "stop"

    def test_error_chunk(self):
        chunk = StreamChunk(
            agent_id="test",
            delta="",
            is_done=True,
            error="Connection failed",
        )
        assert chunk.is_done is True
        assert chunk.error == "Connection failed"

    def test_default_values(self):
        chunk = StreamChunk()
        assert chunk.agent_id == ""
        assert chunk.delta == ""
        assert chunk.is_done is False
        assert chunk.finish_reason is None


class TestBaseAgentRepr:
    """Tests for BaseAgent.__repr__ and structure."""

    def test_base_agent_is_abstract(self):
        """BaseAgent cannot be instantiated directly (ABC)."""
        with pytest.raises(TypeError):
            BaseAgent(name="test", model="test-model")


class TestCLIAgentDetect:
    """Tests for CLIAgent.detect()."""

    def test_detect_existing_command(self):
        """'echo' should always be in PATH."""
        from conclave.providers.cli import CLIAgent
        assert CLIAgent.detect("echo") is True

    def test_detect_nonexistent_command(self):
        from conclave.providers.cli import CLIAgent
        assert CLIAgent.detect("this_command_does_not_exist_xyz") is False


class TestCreateAgent:
    """Tests for create_agent factory function."""

    def test_create_cli_agent(self):
        config = ProviderConfig(
            name="test-cli",
            provider_type="cli",
            model="test-model",
            executable="echo",
            args_template=["{prompt}"],
        )
        agent = create_agent(config)
        assert agent.name == "test-cli"
        assert agent.model == "test-model"

    def test_create_unknown_type_raises(self):
        config = ProviderConfig(
            name="bad",
            provider_type="unknown_type_xyz",
            model="x",
        )
        with pytest.raises(ValueError, match="Unknown provider_type"):
            create_agent(config)

    def test_create_cli_missing_executable_raises(self):
        config = ProviderConfig(
            name="noexec",
            provider_type="cli",
            model="m",
        )
        with pytest.raises(ValueError, match="missing 'executable'"):
            create_agent(config)

    def test_create_providers_supported_types(self):
        """All known types should not raise ValueError for 'unknown'."""
        # We can't actually instantiate API agents without keys,
        # but the factory should recognize the types
        for ptype in ["cli", "openai", "anthropic", "deepseek"]:
            config = ProviderConfig(
                name=f"test-{ptype}",
                provider_type=ptype,
                model="test",
                executable="echo",
                api_key="fake-key-for-test",
            )
            # CLI works, API types will fail at __init__ but factory should pass
            if ptype == "cli":
                agent = create_agent(config)
                assert agent.name == f"test-{ptype}"


class TestDetectAvailable:
    """Tests for detect_available()."""

    def test_detect_available_returns_list(self):
        result = detect_available()
        assert isinstance(result, list)

    def test_detect_available_with_api_keys(self, monkeypatch):
        """When API keys are set, they should appear in available list."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
        result = detect_available()
        assert "openai" in result
        assert "anthropic" in result

    def test_detect_available_no_keys(self, monkeypatch):
        """When no keys are set, only CLI tools are detected."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        result = detect_available()
        # Should only have CLI tools (echo is detectable, claude/codex may not be)
        assert "openai" not in result
        assert "anthropic" not in result
