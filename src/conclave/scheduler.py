"""Async Scheduler V4 — asyncio-based parallel agent execution.

Replaces V3's ThreadPoolExecutor-based Scheduler with pure asyncio:
- run_parallel(agents, request) → list[Message]: parallel execution with timeout + isolation.
- Timeout and error isolation per agent.
- Optional streaming via stream_callback.

Key differences from V3:
- Fully async (asyncio.gather instead of ThreadPoolExecutor).
- Uses V4 types: BaseAgent, RespondRequest, Message.
- Each agent call is an asyncio.Task with its own timeout.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from conclave.message import ErrorCode, Message

from .providers.base import BaseAgent, RespondRequest, StreamChunk


@dataclass
class SchedulerResult:
    """Result of a parallel scheduler run.

    Attributes:
        responses: List of response Messages, one per agent (same order).
        errors: Dict mapping agent index to error message.
        total_elapsed_ms: Total wall-clock time in milliseconds.
        agent_count: Number of agents invoked.
    """

    responses: list[Message] = field(default_factory=list)
    errors: dict[int, str] = field(default_factory=dict)
    total_elapsed_ms: int = 0
    agent_count: int = 0

    @property
    def all_ok(self) -> bool:
        """Whether all agents returned successfully."""
        return len(self.errors) == 0 and all(not r.is_error for r in self.responses)

    @property
    def any_ok(self) -> bool:
        """Whether at least one agent returned successfully."""
        return any(not r.is_error for r in self.responses)


class Scheduler:
    """Async scheduler that runs multiple agents in parallel.

    Each agent is invoked as an asyncio task with individual timeout.
    Errors are isolated — one agent's failure does not affect others.

    Usage:
        scheduler = Scheduler(max_workers=8)
        result = await scheduler.run_parallel(
            agents=[agent1, agent2],
            request=RespondRequest.from_text("What is AI?"),
        )
    """

    def __init__(self, max_workers: int = 8) -> None:
        """Initialize the scheduler.

        Args:
            max_workers: Maximum concurrent agent invocations.
        """
        self.max_workers = max_workers
        self._terminated = False
        self._semaphore = asyncio.Semaphore(max_workers)

    # ── run_parallel ──────────────────────────────────────────────

    async def run_parallel(
        self,
        agents: list[BaseAgent],
        request: RespondRequest,
        timeout: Optional[int] = None,
    ) -> SchedulerResult:
        """Run all agents in parallel with error isolation.

        Args:
            agents: List of BaseAgent instances to invoke.
            request: The request to send to each agent.
            timeout: Per-agent timeout override (seconds). Default: uses request.timeout.

        Returns:
            SchedulerResult with responses list (same order as agents)
            and per-agent error information.
        """
        n = len(agents)
        if n == 0:
            return SchedulerResult(agent_count=0)

        start = time.monotonic()
        per_timeout = timeout or request.timeout or 180

        # Run all agents concurrently with semaphore-based concurrency limiting
        tasks = [self._invoke_one(agent, request, per_timeout) for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        responses: list[Message] = []
        errors: dict[int, str] = {}

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                error_msg = str(result)
                errors[i] = error_msg
                responses.append(
                    Message.error_message(
                        code=ErrorCode.UNKNOWN,
                        message=f"Agent '{agents[i].name}' failed: {error_msg}",
                        retryable=True,
                        agent_id=agents[i].name,
                    )
                )
            elif isinstance(result, Message):
                responses.append(result)
            else:
                errors[i] = f"Unexpected result type: {type(result)}"
                responses.append(
                    Message.error_message(
                        code=ErrorCode.UNKNOWN,
                        message=f"Agent '{agents[i].name}' returned unexpected type: {type(result)}",
                        agent_id=agents[i].name,
                    )
                )

        return SchedulerResult(
            responses=responses,
            errors=errors,
            total_elapsed_ms=elapsed_ms,
            agent_count=n,
        )

    # ── run_parallel_streaming ────────────────────────────────────

    async def run_parallel_streaming(
        self,
        agents: list[BaseAgent],
        request: RespondRequest,
        timeout: Optional[int] = None,
        stream_callback: Optional[Callable[[str, str], Any]] = None,
    ) -> SchedulerResult:
        """Run agents in parallel with streaming, invoking callback per chunk.

        Each agent's respond_stream() is consumed; all chunks are collected
        and the final assembled text is returned as a Message.

        Args:
            agents: List of BaseAgent instances.
            request: The request to send to each agent.
            timeout: Per-agent timeout override.
            stream_callback: Optional async callback(agent_name, delta_text).

        Returns:
            SchedulerResult with assembled response Messages.
        """
        n = len(agents)
        if n == 0:
            return SchedulerResult(agent_count=0)

        start = time.monotonic()
        per_timeout = timeout or request.timeout or 180

        async def _stream_one(agent: BaseAgent) -> Message:
            """Stream from one agent and collect full response."""
            chunks: list[str] = []
            error: Optional[str] = None

            try:
                async with asyncio.timeout(per_timeout):
                    async for chunk in agent.respond_stream(request):
                        if self._terminated:
                            break
                        if chunk.error:
                            error = chunk.error
                            break
                        if chunk.delta:
                            chunks.append(chunk.delta)
                            if stream_callback:
                                try:
                                    result = stream_callback(agent.name, chunk.delta)
                                    if asyncio.iscoroutine(result):
                                        await result
                                except Exception:
                                    pass
                        if chunk.is_done:
                            break
            except asyncio.TimeoutError:
                error = f"Streaming timed out ({per_timeout}s)"
            except Exception as e:
                error = str(e)

            if error:
                return Message.error_message(
                    code=ErrorCode.TIMEOUT if "timed out" in error else ErrorCode.UNKNOWN,
                    message=f"Agent '{agent.name}': {error}",
                    agent_id=agent.name,
                )

            text = "".join(chunks).strip()
            return Message.text_message(
                text=text,
                role="agent",
                agent_id=agent.name,
                model=agent.model,
            )

        # Run all streaming tasks concurrently
        tasks = [_stream_one(agent) for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        responses: list[Message] = []
        errors: dict[int, str] = {}

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                errors[i] = str(result)
                responses.append(
                    Message.error_message(
                        code=ErrorCode.UNKNOWN,
                        message=str(result),
                        agent_id=agents[i].name,
                    )
                )
            elif isinstance(result, Message):
                responses.append(result)
            else:
                errors[i] = f"Unexpected result: {type(result)}"
                responses.append(
                    Message.error_message(
                        code=ErrorCode.UNKNOWN,
                        message=f"Unexpected result: {type(result)}",
                        agent_id=agents[i].name,
                    )
                )

        return SchedulerResult(
            responses=responses,
            errors=errors,
            total_elapsed_ms=elapsed_ms,
            agent_count=n,
        )

    # ── internal ──────────────────────────────────────────────────

    async def _invoke_one(
        self,
        agent: BaseAgent,
        request: RespondRequest,
        timeout: float,
    ) -> Message:
        """Invoke a single agent with timeout and error handling.

        Args:
            agent: The BaseAgent to invoke.
            request: The request to send.
            timeout: Per-agent timeout in seconds.

        Returns:
            A Message (success or error).
        """
        if self._terminated:
            return Message.error_message(
                code=ErrorCode.PROVIDER_UNAVAILABLE,
                message="Scheduler has been terminated",
                agent_id=agent.name,
            )

        async with self._semaphore:
            try:
                async with asyncio.timeout(timeout):
                    return await agent.respond(request)
            except asyncio.TimeoutError:
                return Message.error_message(
                    code=ErrorCode.TIMEOUT,
                    message=f"Agent '{agent.name}' timed out after {timeout}s",
                    retryable=True,
                    agent_id=agent.name,
                )
            except Exception as e:
                return Message.error_message(
                    code=ErrorCode.UNKNOWN,
                    message=f"Agent '{agent.name}' error: {e}",
                    retryable=True,
                    agent_id=agent.name,
                )

    # ── lifecycle ─────────────────────────────────────────────────

    def terminate(self) -> None:
        """Signal termination to all running tasks.

        Tasks should check self._terminated periodically.
        """
        self._terminated = True

    def reset(self) -> None:
        """Reset the termination flag for reuse."""
        self._terminated = False
