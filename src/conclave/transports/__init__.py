"""Transport layer for conclave V4.

Transports define how agents are invoked:
- PythonAgent: direct in-process Python calls (Phase 1, current)
- Future: HTTP REST, gRPC transports

All transports implement the Agent protocol from conclave.graph.
"""

from conclave.transports.python import PythonAgent

__all__ = ["PythonAgent"]
