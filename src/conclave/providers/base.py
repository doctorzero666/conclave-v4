"""Async Agent 基类接口 — V4 providers layer.

Defines the abstract BaseAgent interface that all providers must implement.
All methods are async, using V4's Message types for universal communication.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

from conclave.message import Message


# ── AgentCapabilities ─────────────────────────────────────────────────


@dataclass
class AgentCapabilities:
    """Provider capability declaration.

    Attributes:
        supports_streaming: Whether the agent supports streaming responses.
        supports_images: Whether the agent can process image inputs.
        max_context_tokens: Maximum context window size in tokens.
        models: List of available model identifiers.
    """

    supports_streaming: bool = False
    supports_images: bool = False
    max_context_tokens: int = 128000
    models: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.models is None:
            self.models = []


# ── RespondRequest ────────────────────────────────────────────────────


@dataclass
class RespondRequest:
    """Request payload for agent.respond() and respond_stream().

    Attributes:
        messages: Ordered conversation history as V4 Messages.
        system_prompt: Optional system-level instruction.
        timeout: Maximum time in seconds for the request.
        max_tokens: Maximum tokens in the response (0 = provider default).
    """

    messages: list[Message] = field(default_factory=list)
    system_prompt: Optional[str] = None
    timeout: int = 180
    max_tokens: int = 0

    @classmethod
    def from_text(
        cls,
        text: str,
        system_prompt: Optional[str] = None,
        timeout: int = 180,
        max_tokens: int = 0,
    ) -> RespondRequest:
        """Create a simple request from a single text prompt."""
        from conclave.message import Message

        return cls(
            messages=[Message.text_message(text=text, role="user")],
            system_prompt=system_prompt,
            timeout=timeout,
            max_tokens=max_tokens,
        )


# ── StreamChunk ───────────────────────────────────────────────────────


@dataclass
class StreamChunk:
    """A single token/chunk from a streaming agent response.

    Attributes:
        agent_id: Identifier of the agent producing this chunk.
        delta: Text delta (incremental content).
        is_done: True if this is the final chunk.
        finish_reason: Reason for finishing (e.g., "stop", "length", "timeout").
        error: Error message if the stream encountered a failure.
    """

    agent_id: str = ""
    delta: str = ""
    is_done: bool = False
    finish_reason: Optional[str] = None
    error: Optional[str] = None


# ── BaseAgent ─────────────────────────────────────────────────────────


class BaseAgent(ABC):
    """Abstract base class for all async agents.

    Every agent provider (CLI, OpenAI, Anthropic, DeepSeek, etc.) must
    implement this interface. The respond() method processes a list of V4
    Messages and returns a V4 Message.

    Usage:
        agent = OpenAIProvider(name="openai", model="gpt-5.6-sol", api_key="...")
        request = RespondRequest(messages=[...], system_prompt="...")
        response: Message = await agent.respond(request)
    """

    name: str
    model: str

    def __init__(self, name: str, model: str) -> None:
        """Initialize the agent.

        Args:
            name: Unique agent identifier (e.g., "openai", "claude").
            model: Model identifier (e.g., "gpt-5.6-sol", "claude-sonnet-4").
        """
        self.name = name
        self.model = model

    @abstractmethod
    async def capabilities(self) -> AgentCapabilities:
        """Return this agent's capabilities."""
        ...

    @abstractmethod
    async def respond(self, request: RespondRequest) -> Message:
        """Process a conversation and return a complete response message.

        Args:
            request: The RespondRequest containing messages, system_prompt, etc.

        Returns:
            A V4 Message representing the agent's complete response,
            with agent_id and model fields populated.
        """
        ...

    async def respond_stream(self, request: RespondRequest) -> AsyncIterator[StreamChunk]:
        """Process a conversation and yield response chunks as they arrive.

        Default implementation calls respond() and yields a single chunk.
        Providers that support true streaming should override this method.

        Args:
            request: The RespondRequest containing messages, system_prompt, etc.

        Yields:
            StreamChunk objects as response text arrives incrementally.
        """
        try:
            response = await self.respond(request)
            if response.is_error:
                yield StreamChunk(
                    agent_id=self.name,
                    delta="",
                    is_done=True,
                    error=response.error.message if response.error else "Unknown error",
                )
            else:
                yield StreamChunk(
                    agent_id=self.name,
                    delta=response.text,
                    is_done=True,
                    finish_reason="stop",
                )
        except Exception as e:
            yield StreamChunk(
                agent_id=self.name,
                delta="",
                is_done=True,
                error=str(e),
            )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, model={self.model!r})"
