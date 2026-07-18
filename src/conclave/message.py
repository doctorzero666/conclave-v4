"""Agent Protocol v0.1 message types — universal communication primitives.

Defines the core data types for all agent communication:
- ContentBlock: typed content container (text, image, file)
- Message: a single turn in a deliberation, with parent tracing
- ErrorInfo / ErrorCode: standardized error reporting
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from uuid import UUID


# ── ErrorCode ──────────────────────────────────────────────────────


class ErrorCode(Enum):
    """Unified error codes for all agents and graph operations."""

    # General
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    AUTH_ERROR = "auth_error"

    # Provider
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MODEL_NOT_FOUND = "model_not_found"
    INVALID_REQUEST = "invalid_request"
    CONTENT_FILTER = "content_filter"
    CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"

    # Protocol
    VERSION_MISMATCH = "version_mismatch"
    INVALID_MESSAGE = "invalid_message"
    AGENT_NOT_FOUND = "agent_not_found"

    # Graph
    CYCLE_DETECTED = "cycle_detected"
    NODE_FAILURE = "node_failure"
    GRAPH_TIMEOUT = "graph_timeout"


# ── ErrorInfo ──────────────────────────────────────────────────────


@dataclass
class ErrorInfo:
    """Standardized error payload for agent responses and graph failures.

    Attributes:
        code: Machine-readable error code from ErrorCode enum.
        message: Human-readable error description.
        retryable: Whether the operation can safely be retried.
    """

    code: ErrorCode
    message: str
    retryable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ErrorInfo:
        return cls(
            code=ErrorCode(data["code"]),
            message=data["message"],
            retryable=data.get("retryable", False),
        )


# ── ContentBlock ───────────────────────────────────────────────────


@dataclass
class ContentBlock:
    """Atomic unit of message content — text, image, or file.

    Attributes:
        type: Content type — "text", "image", or "file".
        data: For text: the actual text. For images/files: base64 or URL.
        mime_type: MIME type (e.g., "text/plain", "image/png").
        metadata: Arbitrary key-value metadata.
    """

    type: str  # "text" | "image" | "file"
    data: str
    mime_type: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.type not in ("text", "image", "file"):
            raise ValueError(f"Invalid ContentBlock type: {self.type!r}. Must be 'text', 'image', or 'file'.")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": self.type,
            "data": self.data,
        }
        if self.mime_type:
            result["mime_type"] = self.mime_type
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContentBlock:
        return cls(
            type=data["type"],
            data=data["data"],
            mime_type=data.get("mime_type", ""),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def text(cls, text: str, mime_type: str = "text/plain") -> ContentBlock:
        """Create a text content block."""
        return cls(type="text", data=text, mime_type=mime_type)

    @classmethod
    def image(cls, data: str, mime_type: str = "image/png") -> ContentBlock:
        """Create an image content block. Data is base64 or URL."""
        return cls(type="image", data=data, mime_type=mime_type)

    @classmethod
    def file(cls, data: str, mime_type: str = "application/octet-stream", **metadata: Any) -> ContentBlock:
        """Create a file content block. Data is base64 or URL."""
        return cls(type="file", data=data, mime_type=mime_type, metadata=dict(metadata))


# ── Message ────────────────────────────────────────────────────────


@dataclass
class Message:
    """A single turn in a multi-agent deliberation.

    Attributes:
        id: Unique message identifier (UUID).
        role: Speaker role — "user", "agent", "system", or "judge".
        content: Ordered list of ContentBlocks.
        parent_id: Parent message ID for DAG traceability.
        agent_id: Identifier of the agent that produced this message.
        model: Model name used to generate this message.
        metadata: Arbitrary key-value metadata.
        error: Error information if this message represents a failure.
    """

    id: UUID
    role: str  # "user" | "agent" | "system" | "judge"
    content: list[ContentBlock] = field(default_factory=list)
    parent_id: Optional[UUID] = None
    agent_id: Optional[str] = None
    model: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: Optional[ErrorInfo] = None

    _VALID_ROLES = frozenset({"user", "agent", "system", "judge"})

    def __post_init__(self) -> None:
        if self.role not in self._VALID_ROLES:
            raise ValueError(
                f"Invalid role: {self.role!r}. Must be one of {sorted(self._VALID_ROLES)}."
            )

    @property
    def is_error(self) -> bool:
        """Whether this message represents an error."""
        return self.error is not None

    @property
    def text(self) -> str:
        """Convenience: concatenated text from all text blocks."""
        return "".join(b.data for b in self.content if b.type == "text")

    # ── Factory methods ──────────────────────────────────────────

    @classmethod
    def text_message(
        cls,
        text: str,
        role: str = "user",
        parent_id: Optional[UUID] = None,
        agent_id: Optional[str] = None,
        model: Optional[str] = None,
        **metadata: Any,
    ) -> Message:
        """Create a simple text message."""
        return cls(
            id=uuid.uuid4(),
            role=role,
            content=[ContentBlock.text(text)],
            parent_id=parent_id,
            agent_id=agent_id,
            model=model,
            metadata=dict(metadata),
        )

    @classmethod
    def image_message(
        cls,
        data: str,
        mime_type: str = "image/png",
        role: str = "user",
        parent_id: Optional[UUID] = None,
        agent_id: Optional[str] = None,
        **metadata: Any,
    ) -> Message:
        """Create an image message. Data is base64 or URL."""
        return cls(
            id=uuid.uuid4(),
            role=role,
            content=[ContentBlock.image(data, mime_type)],
            parent_id=parent_id,
            agent_id=agent_id,
            metadata=dict(metadata),
        )

    @classmethod
    def error_message(
        cls,
        code: ErrorCode,
        message: str,
        retryable: bool = False,
        parent_id: Optional[UUID] = None,
        agent_id: Optional[str] = None,
    ) -> Message:
        """Create an error message."""
        return cls(
            id=uuid.uuid4(),
            role="agent",
            content=[],
            parent_id=parent_id,
            agent_id=agent_id,
            error=ErrorInfo(code=code, message=message, retryable=retryable),
        )

    # ── Serialization ────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        result: dict[str, Any] = {
            "id": str(self.id),
            "role": self.role,
            "content": [b.to_dict() for b in self.content],
        }
        if self.parent_id is not None:
            result["parent_id"] = str(self.parent_id)
        if self.agent_id is not None:
            result["agent_id"] = self.agent_id
        if self.model is not None:
            result["model"] = self.model
        if self.metadata:
            result["metadata"] = self.metadata
        if self.error is not None:
            result["error"] = self.error.to_dict()
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Deserialize from a JSON-compatible dictionary."""
        return cls(
            id=UUID(data["id"]),
            role=data["role"],
            content=[ContentBlock.from_dict(b) for b in data.get("content", [])],
            parent_id=UUID(data["parent_id"]) if data.get("parent_id") else None,
            agent_id=data.get("agent_id"),
            model=data.get("model"),
            metadata=data.get("metadata", {}),
            error=ErrorInfo.from_dict(data["error"]) if data.get("error") else None,
        )

    def __repr__(self) -> str:
        role_str = f"{self.role}"
        if self.agent_id:
            role_str += f"/{self.agent_id}"
        if self.model:
            role_str += f"({self.model})"
        preview = self.text[:80] + "..." if len(self.text) > 80 else self.text
        return f"Message(id={self.id}, role={role_str}, text={preview!r})"
