"""Provider factory — create agents from configuration, detect available providers.

This module provides:
- create_agent(config) → BaseAgent: Factory function that instantiates the correct agent.
- detect_available() → list[str]: Scan the environment for available providers.
"""

from __future__ import annotations

import os
from typing import Optional

from conclave.config import ProviderConfig

from .base import BaseAgent
from .cli import CLIAgent
from .openai import OpenAIAgent
from .anthropic import AnthropicAgent
from .deepseek import DeepSeekAgent

__all__ = [
    "create_agent",
    "detect_available",
    # Re-export types for convenience
    "BaseAgent",
    "AgentCapabilities",
    "RespondRequest",
    "StreamChunk",
]


def create_agent(config: ProviderConfig) -> BaseAgent:
    """Create a BaseAgent instance from a ProviderConfig.

    Args:
        config: ProviderConfig dataclass with provider_type, name, model, etc.

    Returns:
        A BaseAgent subclass instance.

    Raises:
        ValueError: If provider_type is unknown.
        FileNotFoundError: If a CLI provider's executable is not found.
    """
    provider_type = config.provider_type.lower()

    if provider_type == "cli":
        if not config.executable:
            raise ValueError(f"CLI provider '{config.name}' is missing 'executable'")
        return CLIAgent(
            name=config.name,
            model=config.model,
            executable=config.executable,
            args_template=config.args_template,
            timeout=config.timeout or 180,
        )

    elif provider_type == "openai":
        api_key = config.api_key or ""
        return OpenAIAgent(
            name=config.name,
            model=config.model,
            api_key=api_key,
            api_base=config.api_base,
            timeout=config.timeout or 180,
        )

    elif provider_type == "anthropic":
        api_key = config.api_key or ""
        return AnthropicAgent(
            name=config.name,
            model=config.model,
            api_key=api_key,
            timeout=config.timeout or 180,
        )

    elif provider_type == "deepseek":
        api_key = config.api_key or ""
        return DeepSeekAgent(
            name=config.name,
            model=config.model,
            api_key=api_key,
            api_base=config.api_base,
            timeout=config.timeout or 180,
        )

    else:
        raise ValueError(
            f"Unknown provider_type '{provider_type}'. "
            f"Supported: cli, openai, anthropic, deepseek"
        )


def detect_available() -> list[str]:
    """Detect which providers are available in the current environment.

    Checks:
    - CLI tools (claude, codex): checks if executable is in PATH.
    - API providers: checks for environment variables.

    Returns:
        List of available provider names (lowercase strings).
    """
    available: list[str] = []

    # CLI providers
    for name in ["claude", "codex"]:
        if CLIAgent.detect(name):
            available.append(name)

    # API providers — check environment variables
    if os.environ.get("OPENAI_API_KEY"):
        available.append("openai")
    if os.environ.get("ANTHROPIC_API_KEY"):
        available.append("anthropic")
    if os.environ.get("DEEPSEEK_API_KEY"):
        available.append("deepseek")

    return available
