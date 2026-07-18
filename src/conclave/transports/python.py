"""PythonAgent — in-process agent transport for V4.

Wraps a V4 BaseAgent instance as the primary transport entry point.
This is the zero-latency, zero-infrastructure path: agents are Python
objects called directly via asyncio.

Usage:
    from conclave.transports import PythonAgent
    from conclave.providers.openai import OpenAIAgent

    agent = PythonAgent(OpenAIAgent(agent_id="gpt4", model="gpt-4o"))
    response = await agent.respond(messages, system_prompt="You are helpful.")
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from conclave.graph import Agent
    from conclave.message import Message


class PythonAgent:
    """In-process transport wrapper for a V4 Agent.

    This is the primary transport for Phase 1 (direct Python calls).
    It simply delegates to the underlying agent with optional middleware
    (logging, retry, timeout, etc.).

    Args:
        agent: The underlying V4 Agent instance.
        name: Optional friendly name (defaults to agent.agent_id).
        timeout: Default timeout in seconds for agent calls.
        retries: Number of retries on transient errors.
    """

    def __init__(
        self,
        agent: "Agent",
        name: Optional[str] = None,
        timeout: float = 180.0,
        retries: int = 0,
    ):
        self._agent = agent
        self.name = name or agent.agent_id
        self.timeout = timeout
        self.retries = retries

    @property
    def agent_id(self) -> str:
        """The underlying agent's ID."""
        return self._agent.agent_id

    @property
    def model(self) -> Optional[str]:
        """The model used by the underlying agent, if available."""
        return getattr(self._agent, "model", None)

    # ── Core Transport Methods ─────────────────────────────────────

    async def respond(
        self,
        messages: list["Message"],
        system_prompt: Optional[str] = None,
    ) -> "Message":
        """Send messages to the agent and get a response.

        This is the primary transport method — matches the Agent protocol
        expected by GraphExecutor.

        Args:
            messages: Conversation history as a list of Messages.
            system_prompt: Optional system prompt.

        Returns:
            The agent's response Message.
        """
        import asyncio

        last_error: Optional[Exception] = None

        for attempt in range(self.retries + 1):
            try:
                return await asyncio.wait_for(
                    self._agent.respond(messages, system_prompt=system_prompt),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError as e:
                last_error = e
                if attempt < self.retries:
                    continue
                from conclave.message import ErrorCode, Message

                return Message.error_message(
                    code=ErrorCode.TIMEOUT,
                    message=f"Agent '{self.agent_id}' timed out after {self.timeout}s",
                    retryable=True,
                    agent_id=self.agent_id,
                )
            except Exception as e:
                last_error = e
                if attempt < self.retries:
                    continue
                from conclave.message import ErrorCode, Message

                return Message.error_message(
                    code=ErrorCode.NODE_FAILURE,
                    message=f"Agent '{self.agent_id}' failed: {e}",
                    retryable=True,
                    agent_id=self.agent_id,
                )

        # Should not reach here, but satisfy type checker
        from conclave.message import ErrorCode, Message

        return Message.error_message(
            code=ErrorCode.UNKNOWN,
            message=f"Agent '{self.agent_id}' failed after {self.retries} retries: {last_error}",
            retryable=False,
            agent_id=self.agent_id,
        )

    async def respond_stream(
        self,
        messages: list["Message"],
        system_prompt: Optional[str] = None,
    ):
        """Stream a response from the agent.

        Yields StreamChunk-like objects if the underlying agent supports streaming.
        Falls back to non-streaming if not supported.

        Args:
            messages: Conversation history.
            system_prompt: Optional system prompt.

        Yields:
            Dicts with keys: delta, index, is_done, finish_reason, error.
        """
        # Check if agent supports streaming
        stream_method = getattr(self._agent, "respond_stream", None)
        if stream_method is not None and callable(stream_method):
            async for chunk in stream_method(messages, system_prompt=system_prompt):
                yield chunk
        else:
            # Fallback: non-streaming → single chunk
            response = await self.respond(messages, system_prompt=system_prompt)
            if response.error:
                yield {
                    "delta": "",
                    "index": 0,
                    "is_done": True,
                    "finish_reason": "error",
                    "error": response.error.message,
                }
            else:
                yield {
                    "delta": response.text,
                    "index": 0,
                    "is_done": True,
                    "finish_reason": "stop",
                    "error": None,
                }

    def capabilities(self) -> dict:
        """Return the agent's capabilities as a dict.

        Returns:
            Dict with keys: agent_id, supported_models, protocols,
            supports_streaming, supports_images, supports_files,
            max_context_tokens, default_model.
        """
        caps_method = getattr(self._agent, "capabilities", None)
        if caps_method is not None and callable(caps_method):
            caps = caps_method()
            if hasattr(caps, "__dict__"):
                return caps.__dict__
            return dict(caps) if isinstance(caps, dict) else {"agent_id": self.agent_id}

        return {
            "agent_id": self.agent_id,
            "supported_models": [self.model] if self.model else [],
            "protocols": ["v0.1"],
            "supports_streaming": hasattr(self._agent, "respond_stream"),
            "supports_images": False,
            "supports_files": False,
            "max_context_tokens": 128000,
            "default_model": self.model or "",
        }

    # ── Convenience ────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"PythonAgent(name={self.name!r}, agent_id={self.agent_id!r}, "
            f"model={self.model!r})"
        )

    @classmethod
    def wrap(cls, agent: "Agent", **kwargs) -> "PythonAgent":
        """Factory: wrap any V4 Agent with sensible defaults."""
        return cls(agent, **kwargs)
