"""Configuration system — ~/.conclave/config.yaml management for V4.

Updated from V3:
- New 'graphs' section for predefined DAG configurations.
- Backward-compatible with V3's 'providers' section.
- New 'default_graph' field.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

CONCLAVE_DIR = Path.home() / ".conclave"
CONFIG_PATH = CONCLAVE_DIR / "config.yaml"
DEFAULT_CACHE_DIR = CONCLAVE_DIR / "cache"


# ── Dataclasses ──────────────────────────────────────────────────────


@dataclass
class ProviderConfig:
    """Single provider/agent configuration.

    Attributes:
        name: Unique agent identifier (e.g., "claude", "openai-gpt5").
        provider_type: "cli" | "openai" | "anthropic" | "deepseek".
        model: Model identifier/name.
        executable: Path/name of CLI executable (for CLI providers).
        args_template: Argument template for CLI; "{prompt}" is replaced.
        api_key: API key for API-based providers.
        api_base: Custom API endpoint.
        timeout: Default timeout in seconds.
        role: "participant" or "judge".
    """

    name: str
    provider_type: str = "cli"
    model: str = ""
    executable: Optional[str] = None
    args_template: Optional[list[str]] = None
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    timeout: int = 180
    role: str = "participant"


@dataclass
class GraphConfig:
    """Predefined deliberation graph configuration.

    Attributes:
        name: Graph name/identifier (e.g., "three_round", "debate").
        description: Human-readable description.
        node_specs: List of node specifications (node_id → agent_ids, prompt_template, etc.).
        edges: List of (from_node, to_node) edge definitions.
        metadata: Arbitrary key-value metadata.
    """

    name: str
    description: str = ""
    node_specs: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    """Conclave V4 global configuration.

    Attributes:
        default_providers: List of default provider names to use.
        judge_provider: Provider name used for judging/synthesis.
        default_rounds: Default number of deliberation rounds.
        default_graph: Default graph name to use (new in V4).
        cache_enabled: Whether response caching is enabled.
        cache_dir: Directory for cached responses.
        cache_ttl_seconds: Cache entry time-to-live.
        cache_max_entries: Maximum cache entries.
        max_cost_usd: Maximum API cost limit (0 = unlimited).
        max_workers: Maximum concurrent workers.
        timeout: Default operation timeout.
        synthesis_enabled: Whether synthesis is enabled.
        providers: Provider configurations keyed by name.
        graphs: Predefined graph configurations keyed by name (new in V4).
    """

    # Default backends
    default_providers: list[str] = field(default_factory=lambda: ["claude", "codex"])
    judge_provider: str = "claude"
    default_rounds: int = 1
    default_graph: str = "three_round"  # New in V4

    # Cache
    cache_enabled: bool = True
    cache_dir: str = str(DEFAULT_CACHE_DIR)
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 1000

    # Limits
    max_cost_usd: float = 0.0  # 0 = unlimited
    max_workers: int = 8
    timeout: int = 180

    # Providers
    providers: dict[str, ProviderConfig] = field(default_factory=dict)

    # Graphs (new in V4)
    graphs: dict[str, GraphConfig] = field(default_factory=dict)

    # Synthesizer
    synthesis_enabled: bool = True

    def get_provider(self, name: str) -> Optional[ProviderConfig]:
        """Get a provider configuration by name."""
        return self.providers.get(name)

    def get_graph(self, name: str) -> Optional[GraphConfig]:
        """Get a graph configuration by name."""
        return self.graphs.get(name)

    def participant_providers(self) -> list[ProviderConfig]:
        """Get all providers with role='participant'."""
        return [p for p in self.providers.values() if p.role == "participant"]


# ── Defaults ─────────────────────────────────────────────────────────


def _default_providers() -> dict[str, ProviderConfig]:
    """Build default provider configurations based on environment."""
    providers: dict[str, ProviderConfig] = {}

    # CLI providers
    providers["claude"] = ProviderConfig(
        name="claude",
        provider_type="cli",
        model="claude-sonnet-4",
        executable="claude",
        args_template=["{prompt}"],
    )
    providers["codex"] = ProviderConfig(
        name="codex",
        provider_type="cli",
        model="gpt-5.6-sol",
        executable="codex",
        args_template=["exec", "{prompt}", "--skip-git-repo-check"],
    )

    # API providers — only if environment variable is set
    if os.environ.get("OPENAI_API_KEY"):
        providers["openai"] = ProviderConfig(
            name="openai",
            provider_type="openai",
            model="gpt-5.6-sol",
            api_key=os.environ["OPENAI_API_KEY"],
        )
    if os.environ.get("ANTHROPIC_API_KEY"):
        providers["anthropic"] = ProviderConfig(
            name="anthropic",
            provider_type="anthropic",
            model="claude-sonnet-4",
            api_key=os.environ["ANTHROPIC_API_KEY"],
        )
    if os.environ.get("DEEPSEEK_API_KEY"):
        providers["deepseek"] = ProviderConfig(
            name="deepseek",
            provider_type="deepseek",
            model="deepseek-v3",
            api_key=os.environ["DEEPSEEK_API_KEY"],
        )

    return providers


def _default_graphs() -> dict[str, GraphConfig]:
    """Build default graph configurations."""
    return {
        "three_round": GraphConfig(
            name="three_round",
            description="V3-compatible 3-round deliberation: initial → critique → revise",
            node_specs=[
                {
                    "id": "round1_initial",
                    "agent_ids": [],  # Filled at runtime
                    "prompt_template": "{{ user_input }}",
                    "system_prompt": "你是一个AI助手，请对用户的问题给出全面、深入的回答。",
                    "deliberation_type": "initial",
                },
                {
                    "id": "round2_critique",
                    "agent_ids": [],
                    "prompt_template": (
                        "以下是其他模型对同一个问题的回答：\n\n"
                        "{{ round1_initial }}\n\n"
                        "请批评以上回答，指出：\n"
                        "1. 事实错误\n"
                        "2. 逻辑缺陷\n"
                        "3. 遗漏的重要方面\n"
                        "4. 可以改进的地方\n\n"
                        "原始问题是：{{ user_input }}"
                    ),
                    "system_prompt": "你是一个严谨的评论家，请客观批评其他模型的回答。",
                    "deliberation_type": "critique",
                },
                {
                    "id": "round3_revise",
                    "agent_ids": [],
                    "prompt_template": (
                        "以下是之前对同一个问题的回答和批评：\n\n"
                        "{{ round1_initial }}\n\n"
                        "批评意见：\n{{ round2_critique }}\n\n"
                        "请根据批评反馈，给出一个改进的、修正后的最终回答。\n\n"
                        "原始问题是：{{ user_input }}"
                    ),
                    "system_prompt": "你是一个AI助手，请综合反馈后给出更完善的回答。",
                    "deliberation_type": "revise",
                },
            ],
            edges=[
                {"from_node": "round1_initial", "to_node": "round2_critique"},
                {"from_node": "round2_critique", "to_node": "round3_revise"},
            ],
        ),
    }


# ── Load / Save ──────────────────────────────────────────────────────


def load_config() -> Config:
    """Load configuration: config.yaml → merge with defaults.

    If config.yaml doesn't exist, returns defaults.
    """
    if not CONFIG_PATH.exists():
        return Config(
            providers=_default_providers(),
            graphs=_default_graphs(),
        )

    with open(CONFIG_PATH) as f:
        raw = yaml.safe_load(f) or {}

    config = Config()

    # Top-level scalar fields
    scalar_keys = [
        "default_providers",
        "judge_provider",
        "default_rounds",
        "default_graph",
        "cache_enabled",
        "cache_dir",
        "cache_ttl_seconds",
        "cache_max_entries",
        "max_cost_usd",
        "max_workers",
        "timeout",
        "synthesis_enabled",
    ]
    for key in scalar_keys:
        if key in raw:
            setattr(config, key, raw[key])

    # Providers — merge with defaults
    config.providers = _default_providers()
    if "providers" in raw:
        for name, pdata in raw["providers"].items():
            if isinstance(pdata, dict):
                config.providers[name] = ProviderConfig(name=name, **pdata)

    # Graphs — merge with defaults (new in V4)
    config.graphs = _default_graphs()
    if "graphs" in raw:
        for name, gdata in raw["graphs"].items():
            if isinstance(gdata, dict):
                config.graphs[name] = GraphConfig(name=name, **gdata)

    return config


def init_config(interactive: bool = False) -> Config:
    """Initialize configuration file.

    Creates ~/.conclave/config.yaml with defaults.
    """
    CONCLAVE_DIR.mkdir(parents=True, exist_ok=True)
    (CONCLAVE_DIR / "cache").mkdir(exist_ok=True)

    config = Config(
        providers=_default_providers(),
        graphs=_default_graphs(),
    )

    # Serialize to YAML
    out: dict[str, Any] = {
        "default_providers": config.default_providers,
        "judge_provider": config.judge_provider,
        "default_rounds": config.default_rounds,
        "default_graph": config.default_graph,
        "cache_enabled": True,
        "cache_dir": "~/.conclave/cache",
        "cache_ttl_seconds": 300,
        "cache_max_entries": 1000,
        "max_cost_usd": 0,
        "max_workers": 8,
        "timeout": 180,
        "synthesis_enabled": True,
        "providers": {
            name: _provider_to_dict(p)
            for name, p in config.providers.items()
        },
        "graphs": {
            name: _graph_to_dict(g)
            for name, g in config.graphs.items()
        },
    }

    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(
            out,
            f,
            default_flow_style=False,
            allow_unicode=True,
            sort_keys=False,
        )

    return config


def validate_config(config: Config) -> list[str]:
    """Validate configuration and return a list of warnings.

    Args:
        config: The Config object to validate.

    Returns:
        List of warning strings. Empty list means no issues.
    """
    warnings: list[str] = []

    if not config.providers:
        warnings.append(
            "No providers configured. Run 'conclave config init' to initialize."
        )

    # Check API provider keys
    api_providers = [
        p for p in config.providers.values()
        if p.provider_type in ("openai", "anthropic", "deepseek")
    ]
    for p in api_providers:
        if p.api_key and len(str(p.api_key)) < 10:
            warnings.append(
                f"Provider '{p.name}' has an api_key that looks too short (< 10 chars)."
            )

    # Check judge provider exists
    if config.judge_provider not in config.providers:
        warnings.append(
            f"Judge provider '{config.judge_provider}' is not defined in providers."
        )

    # Check default_graph exists
    if config.default_graph and config.default_graph not in config.graphs:
        warnings.append(
            f"Default graph '{config.default_graph}' is not defined in graphs. "
            f"Available: {list(config.graphs.keys())}"
        )

    return warnings


# ── Helpers ──────────────────────────────────────────────────────────


def _provider_to_dict(p: ProviderConfig) -> dict[str, Any]:
    """Serialize a ProviderConfig to a dict, omitting None values."""
    result: dict[str, Any] = {
        "provider_type": p.provider_type,
        "model": p.model,
        "role": p.role,
    }
    if p.executable is not None:
        result["executable"] = p.executable
    if p.args_template is not None:
        result["args_template"] = p.args_template
    if p.timeout != 180:
        result["timeout"] = p.timeout
    return result


def _graph_to_dict(g: GraphConfig) -> dict[str, Any]:
    """Serialize a GraphConfig to a dict."""
    result: dict[str, Any] = {}
    if g.description:
        result["description"] = g.description
    if g.node_specs:
        result["node_specs"] = g.node_specs
    if g.edges:
        result["edges"] = g.edges
    return result
