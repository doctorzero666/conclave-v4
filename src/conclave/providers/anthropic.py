"""Async Anthropic Agent — httpx.AsyncClient + SSE streaming.

Communicates via the Anthropic Messages API (/v1/messages).
Supports both synchronous respond() and SSE-based respond_stream().
"""

from __future__ import annotations

import json
from typing import Optional

import httpx

from conclave.message import ContentBlock, ErrorCode, Message

from .base import AgentCapabilities, BaseAgent, RespondRequest, StreamChunk

# Anthropic Messages API defaults
DEFAULT_API_BASE = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicAgent(BaseAgent):
    """Async Anthropic API agent using httpx.AsyncClient.

    Communicates via the Anthropic Messages API, which natively supports
    a system field (unlike OpenAI which uses a system message).

    Usage:
        agent = AnthropicAgent(name="anthropic", model="claude-sonnet-4-20250514", api_key="sk-ant-...")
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
        """Initialize the Anthropic agent.

        Args:
            name: Agent identifier, e.g., "anthropic".
            model: Model name, e.g., "claude-sonnet-4-20250514".
            api_key: Anthropic API key (starts with sk-ant-).
            api_base: Custom API endpoint. Default: https://api.anthropic.com/v1.
            timeout: Default timeout in seconds.
        """
        super().__init__(name=name, model=model)
        self.api_key = api_key
        self.api_base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self.timeout = timeout

        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            headers={
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            },
        )

    # ── capabilities ─────────────────────────────────────────────

    async def capabilities(self) -> AgentCapabilities:
        """Anthropic API supports streaming and images."""
        return AgentCapabilities(
            supports_streaming=True,
            supports_images=True,
            max_context_tokens=200000,
            models=[self.model],
        )

    # ── respond ──────────────────────────────────────────────────

    async def respond(self, request: RespondRequest) -> Message:
        """Synchronous-style call to Anthropic Messages API.

        Args:
            request: RespondRequest with conversation history.

        Returns:
            A V4 Message with the assistant's response.
        """
        timeout_val = request.timeout or self.timeout
        body = self._build_request(request, stream=False)

        try:
            response = await self._client.post(
                f"{self.api_base}/messages",
                json=body,
                timeout=httpx.Timeout(timeout_val),
            )
            response.raise_for_status()
            data = response.json()

            # Anthropic response format: content is an array of blocks
            text = ""
            for block in data.get("content", []):
                if block.get("type") == "text":
                    text += block.get("text", "")

            finish_reason = data.get("stop_reason", "end_turn")

            return Message.text_message(
                text=text.strip(),
                role="agent",
                agent_id=self.name,
                model=self.model,
                metadata={"stop_reason": finish_reason},
            )

        except httpx.HTTPStatusError as e:
            return self._make_error(
                e,
                f"HTTP {e.response.status_code}: {self._extract_error(e)}",
            )
        except httpx.TimeoutException:
            return self._make_error(
                None,
                f"Request timed out ({timeout_val}s)",
                ErrorCode.TIMEOUT,
            )
        except Exception as e:
            return self._make_error(None, f"Request failed: {e}")

    # ── respond_stream ───────────────────────────────────────────

    async def respond_stream(self, request: RespondRequest) -> None:
        """SSE streaming call to Anthropic Messages API.

        Yields:
            StreamChunk objects as text arrives incrementally.
        """
        timeout_val = request.timeout or self.timeout
        body = self._build_request(request, stream=True)

        try:
            async with self._client.stream(
                "POST",
                f"{self.api_base}/messages",
                json=body,
                timeout=httpx.Timeout(timeout_val),
            ) as response:
                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue

                    data_str = line[6:]

                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    event_type = data.get("type", "")

                    if event_type == "message_stop":
                        yield StreamChunk(
                            agent_id=self.name,
                            delta="",
                            is_done=True,
                            finish_reason="end_turn",
                        )
                        return

                    if event_type == "content_block_delta":
                        delta_block = data.get("delta", {})
                        if delta_block.get("type") == "text_delta":
                            yield StreamChunk(
                                agent_id=self.name,
                                delta=delta_block.get("text", ""),
                                is_done=False,
                            )

                    # Error event
                    if event_type == "error":
                        error_msg = data.get("error", {}).get("message", str(data))
                        yield StreamChunk(
                            agent_id=self.name,
                            delta="",
                            is_done=True,
                            error=error_msg,
                        )
                        return

                # End of stream without message_stop
                yield StreamChunk(
                    agent_id=self.name,
                    delta="",
                    is_done=True,
                    finish_reason="end_turn",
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

    def _build_request(self, request: RespondRequest, stream: bool) -> dict:
        """Build the Anthropic Messages API request body.

        Converts V4 Messages to Anthropic's message format.
        The system_prompt goes into the top-level 'system' field.
        """
        # Convert V4 Messages to Anthropic format
        messages: list[dict] = []
        for msg in request.messages:
            role = msg.role
            # Map V4 roles to Anthropic roles
            if role not in ("user", "assistant"):
                role = "user"

            # Build content blocks
            content: list[dict] = []
            for block in msg.content:
                if block.type == "text":
                    content.append({"type": "text", "text": block.data})
                elif block.type == "image":
                    # Determine media_type from mime_type
                    media_type = block.mime_type or "image/png"
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": block.data,
                        },
                    })

            if not content:
                content = [{"type": "text", "text": ""}]

            messages.append({"role": role, "content": content})

        body: dict = {
            "model": self.model,
            "max_tokens": request.max_tokens if request.max_tokens > 0 else 4096,
            "messages": messages,
        }

        if request.system_prompt:
            body["system"] = request.system_prompt

        if stream:
            body["stream"] = True

        return body

    @staticmethod
    def _extract_error(e: httpx.HTTPStatusError) -> str:
        """Extract error detail from HTTP error response."""
        try:
            body = e.response.json()
            if "error" in body:
                error_obj = body["error"]
                if isinstance(error_obj, dict):
                    return error_obj.get("message", str(body))
                return str(error_obj)
            return str(body)
        except Exception:
            return e.response.text[:200]

    def _make_error(
        self,
        http_exc: Optional[httpx.HTTPStatusError],
        message: str,
        code: ErrorCode = ErrorCode.PROVIDER_UNAVAILABLE,
    ) -> Message:
        """Create an error message with appropriate error code."""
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
