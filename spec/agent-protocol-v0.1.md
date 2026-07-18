# Agent Protocol v0.1

> **Status:** Draft  
> **Version:** 0.1.0  
> **Spec last updated:** 2026-07-19  
> **Target implementation:** conclave-llm v4.0.0a1

## 1. Overview

The Agent Protocol defines a universal communication interface between LLM-powered agents in a multi-agent deliberation system. It standardizes message structures, agent capabilities, request/response patterns, and error handling so that any compliant agent can participate in a deliberation graph regardless of its underlying model provider or transport mechanism.

### 1.1 Design Goals

- **Model-agnostic**: Works with OpenAI, Anthropic, DeepSeek, local models, and more
- **Content-block architecture**: Messages carry typed content blocks (text, image, file) rather than plain strings
- **Streaming-native**: First-class streaming support via `respond_stream`
- **Graph-compatible**: Messages carry `parent_id` for traceability through deliberation DAGs
- **Error standardization**: Unified `ErrorCode` enum across all agents
- **Transport flexibility**: Direct Python calls (Phase 1), HTTP REST (Phase 2), gRPC (Phase 3)

### 1.2 Version Negotiation

Agents MUST expose their supported protocol version via `capabilities()`. The orchestrator selects the highest mutually supported version. This spec defines `v0.1`.

```python
# An agent declares:
capabilities() -> AgentCapabilities
#  protocols: ["v0.1"]
```

If no common version is found, the orchestrator MUST raise a `VersionNegotiationError`.

---

## 2. Core Data Types

### 2.1 ContentBlock

A `ContentBlock` is the atomic unit of message content. Each message contains a list of blocks.

| Field      | Type   | Required | Description |
|------------|--------|----------|-------------|
| `type`     | `str`  | Yes      | One of: `"text"`, `"image"`, `"file"` |
| `mime_type`| `str`  | No       | MIME type (e.g., `"text/plain"`, `"image/png"`, `"application/pdf"`). Defaults to `"text/plain"` for text blocks |
| `data`     | `str`  | Yes      | For text: the actual text content. For images/files: base64-encoded data or a URL |
| `metadata` | `dict` | No       | Arbitrary key-value metadata (e.g., `{"filename": "report.pdf", "size_bytes": 1024}`) |

```python
@dataclass
class ContentBlock:
    type: str               # "text" | "image" | "file"
    data: str               # text content or base64/URL
    mime_type: str = ""     # e.g., "text/plain", "image/png"
    metadata: dict = field(default_factory=dict)
```

### 2.2 Message

A `Message` represents a single turn in the deliberation.

| Field        | Type                  | Required | Description |
|--------------|-----------------------|----------|-------------|
| `id`         | `UUID`                | Yes      | Unique message identifier |
| `parent_id`  | `Optional[UUID]`      | No       | Parent message ID for threading/tracing through the DAG |
| `role`       | `str`                 | Yes      | One of: `"user"`, `"agent"`, `"system"`, `"judge"` |
| `agent_id`   | `Optional[str]`       | No       | Identifier of the agent that produced this message |
| `model`      | `Optional[str]`       | No       | Model name used (e.g., `"gpt-4o"`, `"claude-sonnet-4-20250514"`) |
| `content`    | `list[ContentBlock]`  | Yes      | Ordered list of content blocks |
| `metadata`   | `dict`                | No       | Arbitrary metadata (e.g., `{"temperature": 0.7, "tokens_used": 512}`) |
| `error`      | `Optional[ErrorInfo]` | No       | Error information if the message represents a failure |

```python
@dataclass
class Message:
    id: UUID
    role: str                          # "user" | "agent" | "system" | "judge"
    content: list[ContentBlock] = field(default_factory=list)
    parent_id: Optional[UUID] = None
    agent_id: Optional[str] = None
    model: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    error: Optional[ErrorInfo] = None
```

#### Factory Methods

```python
@classmethod
def text_message(cls, text: str, role: str = "user", **kwargs) -> Message:
    """Create a simple text message."""

@classmethod
def image_message(cls, data: str, mime_type: str = "image/png", role: str = "user", **kwargs) -> Message:
    """Create an image message (data is base64 or URL)."""
```

#### Serialization

```python
def to_dict(self) -> dict:
    """Serialize to a JSON-compatible dictionary."""

@classmethod
def from_dict(cls, data: dict) -> Message:
    """Deserialize from a JSON-compatible dictionary."""
```

### 2.3 ErrorInfo

Standardized error reporting for all agents.

| Field       | Type        | Required | Description |
|-------------|-------------|----------|-------------|
| `code`      | `ErrorCode` | Yes      | Machine-readable error code |
| `message`   | `str`       | Yes      | Human-readable error description |
| `retryable` | `bool`      | Yes      | Whether the operation can be retried |

### 2.4 ErrorCode Enum

```python
class ErrorCode(Enum):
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
```

---

## 3. Agent Interface

Every agent MUST implement:

### 3.1 `capabilities() -> AgentCapabilities`

```python
@dataclass
class AgentCapabilities:
    agent_id: str                      # Unique agent identifier
    supported_models: list[str]        # e.g., ["gpt-4o", "gpt-4o-mini"]
    protocols: list[str]               # e.g., ["v0.1"]
    supports_streaming: bool
    supports_images: bool = False
    supports_files: bool = False
    max_context_tokens: int = 128000
    default_model: str = ""
```

### 3.2 `respond(request: Request) -> Response`

Synchronous (can be wrapped in asyncio thread pool).

```python
@dataclass
class Request:
    messages: list[Message]            # Conversation history
    system_prompt: Optional[str] = None
    model: Optional[str] = None        # Override default model
    temperature: float = 0.7
    max_tokens: int = 4096
    metadata: dict = field(default_factory=dict)

@dataclass
class Response:
    message: Message                   # The agent's response message
    model: str                         # Actual model used
    usage: Optional[UsageInfo] = None  # Token usage stats

@dataclass
class UsageInfo:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
```

### 3.3 `respond_stream(request: Request) -> AsyncIterator[StreamChunk]`

Async generator for streaming responses.

```python
@dataclass
class StreamChunk:
    delta: str                         # Incremental text
    index: int = 0                     # Chunk sequence number
    is_done: bool = False              # True on final chunk
    finish_reason: Optional[str] = None  # "stop", "length", "content_filter"
    error: Optional[ErrorInfo] = None
```

---

## 4. Transport Layers

### Phase 1: Direct Python Calls (current)

Agents are instantiated as Python objects. The `GraphExecutor` calls `agent.respond()` directly. This is the zero-latency, zero-infrastructure path.

```python
agent = OpenAIAgent(agent_id="gpt-4", model="gpt-4o")
response = agent.respond(request)
```

### Phase 2: HTTP REST (planned)

Agents expose a REST API. The orchestrator uses `httpx` to communicate.

```
POST /v0.1/respond
POST /v0.1/respond_stream  (SSE)
GET  /v0.1/capabilities
```

Request/Response bodies are JSON-serialized per the `to_dict()`/`from_dict()` contract.

### Phase 3: gRPC (planned)

For high-throughput, low-latency scenarios. Protocol buffers definitions TBD.

---

## 5. Request/Response Lifecycle

```
┌──────────┐     Request      ┌──────────┐
│Orchestrator│ ──────────────> │  Agent   │
│(GraphExec) │                 │          │
│           │ <────────────── │          │
└──────────┘     Response     └──────────┘
```

1. Orchestrator constructs a `Request` from upstream messages
2. Calls `agent.respond(request)` or `respond_stream(request)`
3. Agent processes the request through its model provider
4. Agent returns a `Response` containing a `Message` with `parent_id` referencing the input message
5. On error, the `Message.error` field is populated with `ErrorInfo`

---

## 6. Graph Integration

Messages flowing through a `DeliberationGraph` maintain traceability via `parent_id` chains:

```
User Message (id=A)
  ├── Node 1 Agent Response (id=B, parent_id=A)
  │     ├── Node 2 Agent Response (id=C, parent_id=B)
  │     └── Node 3 Agent Response (id=D, parent_id=B)
  └── Node 4 Agent Response (id=E, parent_id=C)
```

The `GraphExecutor` is responsible for:
- Passing the correct `parent_id` when constructing `Request` objects
- Collecting upstream messages as conversation context
- Isolating node failures (a failed agent doesn't crash the graph)

---

## 7. Example: Minimal Message Exchange

```python
from conclave.message import Message, ContentBlock, ErrorCode

# User sends a question
user_msg = Message.text_message(
    text="What are the trade-offs between microservices and monoliths?",
    role="user",
)

# Agent responds
agent_msg = Message.text_message(
    text="Microservices offer independent scaling and deployment...",
    role="agent",
    agent_id="claude-sonnet",
    model="claude-sonnet-4-20250514",
    parent_id=user_msg.id,
)

# Serialize for transport
payload = agent_msg.to_dict()
# {"id": "...", "role": "agent", "content": [{"type": "text", ...}], ...}

# Deserialize on the other side
restored = Message.from_dict(payload)
```

---

## 8. Changelog

| Version | Date       | Changes |
|---------|------------|---------|
| 0.1.0   | 2026-07-19 | Initial draft. Message, ContentBlock, ErrorCode, Agent interface, Graph integration. |
