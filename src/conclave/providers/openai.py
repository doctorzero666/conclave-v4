"""Async OpenAI Agent — httpx.AsyncClient + SSE streaming.

Communicates via the OpenAI Chat Completions API (/v1/chat/completions).
Supports both synchronous respond() and SSE-based respond_stream().
"""

from __future__ import annotations

import json
from typing import Optional

import httpx

from conclave.message import ContentBlock, ErrorCode, Message

from .base import AgentCapabilities, BaseAgent, RespondRequest, StreamChunk

# Default API endpoint
DEFAULT_API_BASE = "https://api.openai.com/v1"


class OpenAIAgent(BaseAgent):
    """Async OpenAI API agent using httpx.AsyncClient.

    Supports:
    - Standard /v1/chat/completions endpoint
    - Custom api_base (for compatible APIs)
    - SSE streaming via respond_stream()

    Usage:
        agent = OpenAIAgent(name="openai", model="gpt-5.6-sol", api_key="sk-...")
        response = await agent.respond(RespondRequest.from_text("Hello!"))
    """

    def __init__(
        self,
        name: str,
        model: str,
        api_key: str,
        api_base: Optional[str] = None,
        timeout: int = 180,
    ) -> None:
        """Initialize the OpenAI agent.

        Args:
            name: Agent identifier, e.g., "openai".
            model: Model name, e.g., "gpt-5.6-sol".
            api_key: OpenAI API key.
            api_base: Custom API endpoint. Default: https://api.openai.com/v1.
            timeout: Default timeout in seconds.
        """
        super().__init__(name=name, model=model)
        self.api_key = api_key
        self.api_base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self.timeout = timeout

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    # ── capabilities ─────────────────────────────────────────────

    async def capabilities(self) -> AgentCapabilities:
        """OpenAI API supports streaming and images."""
        return AgentCapabilities(
            supports_streaming=True,
            supports_images=True,
            max_context_tokens=128000,
            models=[self.model],
        )

    # ── respond ──────────────────────────────────────────────────

    async def respond(self, request: RespondRequest) -> Message:
        """Synchronous-style call to OpenAI Chat API, returns complete response.

        Args:
            request: RespondRequest with conversation history.

        Returns:
            A V4 Message with the assistant's response.
        """
        messages = self._build_messages(request.messages, request.system_prompt)
        timeout_val = request.timeout or self.timeout

        try:
            response = await self._client.post(
                f"{self.api_base}/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    **({"max_tokens": request.max_tokens} if request.max_tokens > 0 else {}),
                },
                timeout=httpx.Timeout(timeout_val),
            )
            response.raise_for_status()
            data = response.json()

            choice = data["choices"][0]
            text = (choice["message"].get("content") or "").strip()
            finish_reason = choice.get("finish_reason", "stop")

            return Message.text_message(
                text=text,
                role="agent",
                agent_id=self.name,
                model=self.model,
                metadata={"finish_reason": finish_reason},
            )

        except httpx.HTTPStatusError as e:
            return self._make_error(
                e,
                f"HTTP {e.response.status_code}: {self._extract_error(e)}",
            )
        except httpx.TimeoutException:
            return self._make_error(None, f"Request timed out ({timeout_val}s)", ErrorCode.TIMEOUT)
        except Exception as e:
            return self._make_error(None, f"Request failed: {e}")

    # ── respond_stream ───────────────────────────────────────────

    async def respond_stream(self, request: RespondRequest) -> None:
        """SSE streaming call to OpenAI Chat API.

        Yields:
            StreamChunk objects as text arrives incrementally.
        """
        messages = self._build_messages(request.messages, request.system_prompt)
        timeout_val = request.timeout or self.timeout

        try:
            async with self._client.stream(
                "POST",
                f"{self.api_base}/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": True,
                    "stream_options": {"include_usage": False},
                    **({"max_tokens": request.max_tokens} if request.max_tokens > 0 else {}),
                },
                timeout=httpx.Timeout(timeout_val),
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]  # strip "data: " prefix

                    if data_str == "[DONE]":
                        yield StreamChunk(
                            agent_id=self.name,
                            delta="",
                            is_done=True,
                            finish_reason="stop",
                        )
                        return

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    delta = data.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content", "")
                    finish_reason = data.get("choices", [{}])[0].get("finish_reason")

                    if finish_reason:
                        yield StreamChunk(
                            agent_id=self.name,
                            delta=content,
                            is_done=True,
                            finish_reason=finish_reason,
                        )
                        return
                    elif content:
                        yield StreamChunk(
                            agent_id=self.name,
                            delta=content,
                            is_done=False,
                        )

        except httpx.HTTPStatusError as e:
            yield StreamChunk(
                agent_id=self.name,
                delta="",
                is_done=True,
                error=f"HTTP {e.response.status_code}: {self._extract_error(e)}",
            )
        except Exception as e:
            yield StreamChunk(
                agent_id=self.name,
                delta="",
                is_done=True,
                error=f"Streaming request failed: {e}",
            )

    # ── internal helpers ─────────────────────────────────────────

    def _build_messages(
        self,
        messages: list[Message],
        system_prompt: Optional[str],
    ) -> list[dict]:
        """Convert V4 Messages to OpenAI-compatible message dicts."""
        result: list[dict] = []

        if system_prompt:
            result.append({"role": "system", "content": system_prompt})

        for msg in messages:
            # Map V4 roles to OpenAI roles
            role = msg.role
            if role not in ("user", "assistant", "system"):
                role = "user"  # fallback

            # Build content: text + optional images
            text_parts: list[str] = []
            images: list[dict] = []
            for block in msg.content:
                if block.type == "text":
                    text_parts.append(block.data)
                elif block.type == "image":
                    images.append({
                        "type": "image_url",
                        "image_url": {"url": block.data, "detail": "auto"},
                    })

            if images and not text_parts:
                # Image-only message
                content: str | list[dict] = [{"type": "text", "text": ""}] + images
            elif images:
                content = [{"type": "text", "text": "\n".join(text_parts)}] + images
            else:
                content = "\n".join(text_parts)

            result.append({"role": role, "content": content})

        return result

    @staticmethod
    def _extract_error(e: httpx.HTTPStatusError) -> str:
        """Extract error detail from HTTP error response."""
        try:
            body = e.response.json()
            if "error" in body:
                return body["error"].get("message", str(body))
            return str(body)
        except Exception:
            return e.response.text[:200]

    def _make_error(
        self,
        http_exc: Optional[httpx.HTTPStatusError],
        message: str,
        code: ErrorCode = ErrorCode.PROVIDER_UNAVAILABLE,
    ) -> Message:
        """Create an error message."""
        if http_exc is not None:
            if http_exc.response.status_code == 401:
                code = ErrorCode.AUTH_ERROR
            elif http_exc.response.status_code == 429:
                code = ErrorCode.RATE_LIMITED
            elif http_exc.response.status_code == 400:
                code = ErrorCode.INVALID_REQUEST

        return Message.error_message(
            code=code,
            message=message,
            retryable=code in (ErrorCode.TIMEOUT, ErrorCode.RATE_LIMITED),
            agent_id=self.name,
        )

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()
