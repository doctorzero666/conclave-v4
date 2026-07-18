# conclave v4

> **Multi-agent deliberation protocol engine — DAG-based orchestration of LLM agents.**

Conclave V4 is a complete redesign of the multi-model deliberation engine. Instead of the hardcoded 3-round pipeline in V3, V4 introduces a **declarative DAG (Directed Acyclic Graph)** architecture where you define deliberation workflows as graphs of agent nodes connected by edges.

## What's New in V4

- **DAG-based deliberation**: Define arbitrary agent collaboration topologies — not just linear rounds
- **Agent Protocol v0.1**: Standardized message format (`ContentBlock`, `ErrorCode`, `Message`) for model-agnostic communication
- **Async-native**: Pure `asyncio` execution with parallel node evaluation via topological sort
- **Content-block architecture**: Messages carry typed blocks (text, image, file) instead of plain strings
- **Failure isolation**: A failed agent doesn't crash the entire graph
- **Pluggable transport**: Direct Python calls (now), HTTP REST (Phase 2), gRPC (Phase 3)
- **Preset graphs**: `create_three_round_graph()` for V3-compatible migration

## Architecture

```
┌──────────────────────────────────────────────────┐
│                  DeliberationGraph               │
│                                                  │
│   NodeSpec("init")    NodeSpec("critique")       │
│   ┌──────────┐        ┌──────────┐              │
│   │ agent_a  │───────>│ agent_a  │────┐         │
│   │ agent_b  │──┐     │ agent_b  │──┐ │         │
│   └──────────┘  │     └──────────┘  │ │         │
│                 │                   │ │         │
│                 ▼                   ▼ ▼         │
│            NodeSpec("revise")   NodeSpec("judge")│
│            ┌──────────┐        ┌──────────┐     │
│            │ agent_a  │        │  judge   │     │
│            │ agent_b  │        └──────────┘     │
│            └──────────┘                         │
└──────────────────────────────────────────────────┘
```

## Quick Start

```bash
pip install -e ".[dev]"
```

```python
import asyncio
from conclave.graph import Graph, NodeSpec, Edge, GraphExecutor, create_three_round_graph
from conclave.message import Message

# Create a V3-compatible 3-round deliberation graph
graph = create_three_round_graph(
    agent_ids=["claude-sonnet", "gpt-4o", "deepseek-v3"],
    prompt="What is the future of quantum computing?",
)

# Execute it
executor = GraphExecutor(graph)
result = asyncio.run(executor.run(Message.text_message("What is the future of quantum computing?")))

for msg in result:
    print(f"[{msg.agent_id}] {msg.content[0].data[:200]}...")
```

### Define a Custom Graph

```python
graph = Graph(
    nodes=[
        NodeSpec(id="brainstorm", agent_ids=["claude", "gpt"],
                 prompt_template="Generate ideas about {{ topic }}"),
        NodeSpec(id="critique", agent_ids=["claude", "gpt"],
                 prompt_template="Critique these ideas:\n{{ brainstorm }}"),
        NodeSpec(id="synthesize", agent_ids=["judge"],
                 prompt_template="Synthesize:\n{{ brainstorm }}\n{{ critique }}"),
    ],
    edges=[
        Edge(from_node="brainstorm", to_node="critique"),
        Edge(from_node="brainstorm", to_node="synthesize"),
        Edge(from_node="critique", to_node="synthesize"),
    ],
)

# Validate: checks for cycles and type consistency
graph.validate()
```

## Project Structure

```
conclave-v4/
├── pyproject.toml
├── README.md
├── spec/
│   └── agent-protocol-v0.1.md    # Protocol specification
├── src/
│   └── conclave/
│       ├── __init__.py            # Version + exports
│       ├── message.py             # Message, ContentBlock, ErrorCode
│       ├── graph.py               # DeliberationGraph + GraphExecutor
│       └── cli.py                 # Placeholder for CLI entry point
└── tests/
    └── ...
```

## Dependencies

- **click** (>=8.1): CLI framework
- **rich** (>=13.0): Beautiful terminal output
- **httpx** (>=0.27): Async HTTP client (Phase 2 transport)
- **pyyaml** (>=6.0): Configuration parsing
- **jinja2** (>=3.1): Prompt templating in graph nodes

## Development

```bash
# Install in dev mode
pip install -e ".[dev]"

# Run tests
pytest

# Lint
ruff check src/
```

## Migration from V3

V3's `DeliberationEngine.run(prompt, rounds=3)` is equivalent to:

```python
graph = create_three_round_graph(agent_ids=["claude", "gpt", "deepseek"])
executor = GraphExecutor(graph)
result = await executor.run(Message.text_message(prompt))
```

The `create_three_round_graph()` preset generates:
- **Round 1 (INITIAL)**: All agents answer independently
- **Round 2 (CRITIQUE)**: All agents critique others' answers
- **Round 3 (REVISE)**: All agents revise based on feedback

## License

MIT
