"""conclave v4.0.0a1 — DAG-based multi-agent deliberation protocol engine."""

__version__ = "4.0.0a1"

from conclave.message import ContentBlock, ErrorCode, ErrorInfo, Message
from conclave.graph import (
    Edge,
    Graph,
    GraphExecutor,
    NodeSpec,
    create_three_round_graph,
)
from conclave.protocol import (
    DeliberationResult,
    DeliberationRound,
    ProviderResponse,
    RoundType,
    StreamChunk,
    SynthesisConsensus,
    SynthesisDivergence,
    SynthesisInsight,
    SynthesisReport,
    SynthesisStatus,
)
from conclave.synthesizer import Synthesizer
from conclave.engine import DeliberationEngine, create_engine
from conclave.transports import PythonAgent

__all__ = [
    # Version
    "__version__",
    # Message protocol (V4)
    "Message",
    "ContentBlock",
    "ErrorInfo",
    "ErrorCode",
    # Graph (V4)
    "NodeSpec",
    "Edge",
    "Graph",
    "GraphExecutor",
    "create_three_round_graph",
    # Protocol (V3 backward compat)
    "ProviderResponse",
    "StreamChunk",
    "DeliberationRound",
    "DeliberationResult",
    "SynthesisConsensus",
    "SynthesisDivergence",
    "SynthesisInsight",
    "SynthesisReport",
    "SynthesisStatus",
    "RoundType",
    # Synthesizer (V4)
    "Synthesizer",
    # Engine (V4)
    "DeliberationEngine",
    "create_engine",
    # Transports
    "PythonAgent",
]
