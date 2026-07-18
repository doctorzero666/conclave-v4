"""CLI entry point — conclave V4.

Commands:
    conclave run PROMPT              Run multi-model deliberation
    conclave config init             Initialize configuration
    conclave config show             Show current configuration
    conclave graph list              List available DAG graphs
    conclave graph show [NAME]       Show graph topology
    conclave spec                    Output Agent Protocol spec

V4 additions:
    --graph CUSTOM_GRAPH             specify a custom DAG for deliberation
    conclave graph list/show          manage predefined DAGs
    conclave spec                     output Agent Protocol spec
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from . import __version__

console = Console()


# ── Spec command ───────────────────────────────────────────────────


@click.group()
@click.version_option(__version__, prog_name="conclave")
def main() -> None:
    """conclave v4 — DAG-based multi-agent deliberation protocol engine.

    One command to run multi-model deliberation with automatic synthesis.
    Powered by a declarative DAG graph execution engine.
    """


# ── Run Command ────────────────────────────────────────────────────


@main.command()
@click.argument("prompt")
@click.option(
    "--providers", "-p",
    default=None,
    help="Comma-separated provider list (default: from config.yaml)",
)
@click.option(
    "--rounds", "-r",
    type=int,
    default=None,
    help="Deliberation rounds: 1/2/3 (default: config or 1)",
)
@click.option(
    "--graph", "-g",
    "graph_name",
    default=None,
    help="Custom DAG graph name (overrides --rounds)",
)
@click.option(
    "--format", "-f", "fmt",
    type=click.Choice(["markdown", "json"]),
    default="markdown",
    help="Output format",
)
@click.option(
    "--diff/--no-diff",
    default=False,
    help="Diff view (effective with 2 providers)",
)
@click.option(
    "--no-cache",
    is_flag=True,
    default=False,
    help="Skip cache",
)
@click.option(
    "--copy",
    is_flag=True,
    default=False,
    help="Copy to clipboard",
)
@click.option(
    "--timeout", "-t",
    type=int,
    default=None,
    help="Timeout in seconds",
)
@click.option(
    "--max-cost",
    type=float,
    default=None,
    help="Max cost in USD",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Verbose output",
)
@click.option(
    "--no-synthesis",
    is_flag=True,
    default=False,
    help="Skip synthesis",
)
def run(
    prompt: str,
    providers: Optional[str],
    rounds: Optional[int],
    graph_name: Optional[str],
    fmt: str,
    diff: bool,
    no_cache: bool,
    copy: bool,
    timeout: Optional[int],
    max_cost: Optional[float],
    verbose: bool,
    no_synthesis: bool,
) -> None:
    """Run multi-model deliberation on a PROMPT."""
    import asyncio
    import time

    # Load config
    config = _load_config()
    if config is None:
        console.print("[red]Error: No config found. Run 'conclave config init' first.[/red]")
        sys.exit(1)

    # Parameter defaults from config
    if rounds is None:
        rounds = getattr(config, "default_rounds", 1)
    if timeout is None:
        timeout = getattr(config, "timeout", 180)
    if max_cost is None:
        max_cost = getattr(config, "max_cost_usd", 0.0)

    # Build agents from config
    agent_registry, judge_agent_id = _build_agents_from_config(config, providers)
    if not agent_registry:
        console.print("[red]Error: No agents available. Run 'conclave config init'.[/red]")
        sys.exit(1)

    # Create engine
    engine = _create_engine(agent_registry, judge_agent_id, config)

    # Determine execution mode
    t_start = time.monotonic()

    try:
        if graph_name:
            # V4 mode: execute custom graph
            result = _run_with_graph(engine, graph_name, prompt)
        else:
            # V3-compatible mode: execute rounds
            if rounds >= 3 and not no_synthesis:
                _judge_id = judge_agent_id
            else:
                _judge_id = None
                engine.judge_agent_id = None

            result = asyncio.run(
                engine.run(
                    prompt=prompt,
                    rounds=rounds,
                    timeout=timeout,
                    max_cost=max_cost,
                    synthesis_enabled=(rounds >= 3 and not no_synthesis),
                )
            )

        # Ensure duration is set
        if result.total_duration_ms == 0:
            result.total_duration_ms = int((time.monotonic() - t_start) * 1000)

        # Display
        _display_result(result, fmt, diff)

        # Clipboard
        if copy:
            _copy_to_clipboard(result)

        # Exit code
        if hasattr(result, 'failed_providers') and result.failed_providers:
            has_any_ok = any(r.any_ok for r in result.rounds) if result.rounds else False
            sys.exit(2 if has_any_ok else 1)
        sys.exit(0)

    except KeyboardInterrupt:
        console.print("\n[yellow]Deliberation interrupted[/yellow]")
        sys.exit(130)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


# ── Config Commands ────────────────────────────────────────────────


@main.group()
def config() -> None:
    """Manage configuration (~/.conclave/config.yaml)."""


@config.command("init")
def config_init() -> None:
    """Initialize configuration file."""
    cfg_path = _get_config_path()
    if cfg_path.exists():
        console.print(f"[yellow]Config already exists at {cfg_path}[/yellow]")
        if not click.confirm("Overwrite?"):
            return

    # Interactive setup
    console.print("[bold]conclave v4 — Configuration Setup[/bold]\n")

    providers_config: dict[str, dict] = {}

    # Ask for OpenAI
    if click.confirm("Configure OpenAI?", default=True):
        api_key = click.prompt("OpenAI API key", hide_input=True, default="")
        model = click.prompt("Model", default="gpt-4o")
        base_url = click.prompt("Base URL (press Enter for default)", default="")
        providers_config["openai"] = {
            "provider_type": "openai",
            "model": model,
            "api_key": api_key or "${OPENAI_API_KEY}",
        }
        if base_url:
            providers_config["openai"]["base_url"] = base_url

    # Ask for Anthropic
    if click.confirm("Configure Anthropic?", default=True):
        api_key = click.prompt("Anthropic API key", hide_input=True, default="")
        model = click.prompt("Model", default="claude-sonnet-4-20250514")
        base_url = click.prompt("Base URL (press Enter for default)", default="")
        providers_config["anthropic"] = {
            "provider_type": "anthropic",
            "model": model,
            "api_key": api_key or "${ANTHROPIC_API_KEY}",
        }
        if base_url:
            providers_config["anthropic"]["base_url"] = base_url

    # Ask for DeepSeek
    if click.confirm("Configure DeepSeek?", default=False):
        api_key = click.prompt("DeepSeek API key", hide_input=True, default="")
        model = click.prompt("Model", default="deepseek-chat")
        base_url = click.prompt("Base URL (press Enter for default)", default="")
        providers_config["deepseek"] = {
            "provider_type": "deepseek",
            "model": model,
            "api_key": api_key or "${DEEPSEEK_API_KEY}",
        }
        if base_url:
            providers_config["deepseek"]["base_url"] = base_url

    # Ask for CLI (local)
    if click.confirm("Configure CLI provider (local codex)?", default=False):
        model = click.prompt("Model", default="codex-cli")
        providers_config["cli"] = {
            "provider_type": "cli",
            "model": model,
            "api_key": "",
        }

    if not providers_config:
        console.print("[yellow]No providers configured.[/yellow]")
        return

    # Default providers
    default_providers = list(providers_config.keys())
    console.print(f"\nProviders configured: {', '.join(default_providers)}")

    judge = click.prompt(
        "Judge provider for synthesis",
        default=default_providers[0] if default_providers else "",
        type=click.Choice(default_providers + [""]),
    )

    default_rounds = click.prompt("Default rounds (1-3)", type=int, default=3)

    # Build config dict
    config_data = {
        "version": "4.0.0",
        "default_providers": default_providers,
        "judge_provider": judge or default_providers[0],
        "default_rounds": default_rounds,
        "timeout": 180,
        "max_cost_usd": 1.0,
        "max_workers": 8,
        "cache_enabled": False,
        "cache_dir": "~/.conclave/cache",
        "providers": providers_config,
    }

    # Write config
    import yaml

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_data, f, allow_unicode=True, default_flow_style=False)

    console.print(f"\n[green]✓[/green] Configuration saved to {cfg_path}")
    console.print(f"[dim]{len(providers_config)} provider(s) configured[/dim]")


@config.command("show")
def config_show() -> None:
    """Show current configuration."""
    config = _load_config()
    if config is None:
        console.print("[red]No config found. Run 'conclave config init'.[/red]")
        return

    console.print(f"[bold]conclave v{__version__} Configuration[/bold]\n")
    console.print(f"  Default providers: {', '.join(getattr(config, 'default_providers', []))}")
    console.print(f"  Judge: {getattr(config, 'judge_provider', 'none')}")
    console.print(f"  Default rounds: {getattr(config, 'default_rounds', 1)}")
    console.print(f"  Cache: {'enabled' if getattr(config, 'cache_enabled', False) else 'disabled'}")

    providers = getattr(config, 'providers', {})
    console.print(f"\n[bold]Providers ({len(providers)}):[/bold]")
    for name, pc in providers.items():
        provider_type = pc.get("provider_type", "unknown") if isinstance(pc, dict) else getattr(pc, "provider_type", "unknown")
        model = pc.get("model", "unknown") if isinstance(pc, dict) else getattr(pc, "model", "unknown")
        console.print(f"  [{name}] {provider_type} · {model}")


# ── Graph Commands ─────────────────────────────────────────────────


@main.group()
def graph() -> None:
    """Manage deliberation DAG graphs."""


@graph.command("list")
def graph_list() -> None:
    """List available predefined DAG graphs."""
    from .engine import _PREDEFINED_GRAPHS

    table = Table(title="Available Deliberation Graphs")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="dim")

    for name, entry in _PREDEFINED_GRAPHS.items():
        table.add_row(name, entry["description"])

    console.print(table)
    console.print("\n[dim]Use 'conclave run --graph <name> PROMPT' to execute a specific graph.[/dim]")


@graph.command("show")
@click.argument("name", default="three_round")
def graph_show(name: str) -> None:
    """Show DAG graph topology.

    Displays nodes and edges for the specified graph.
    """
    from .graph import create_three_round_graph

    if name == "three_round":
        g = create_three_round_graph(agent_ids=["agent1", "agent2"])
    else:
        console.print(f"[red]Unknown graph: {name}[/red]")
        console.print("[dim]Available: three_round[/dim]")
        return

    # Build tree visualization
    root = Tree(f"[bold cyan]Graph: {name}[/bold cyan]")
    for node in g.nodes:
        node_tree = root.add(
            f"[bold]{node.id}[/bold]  [dim]({node.deliberation_type})[/dim]"
        )
        node_tree.add(f"Agents: {', '.join(node.agent_ids)}")
        if node.system_prompt:
            preview = node.system_prompt[:80] + "..." if len(node.system_prompt) > 80 else node.system_prompt
            node_tree.add(f"System: {preview}")

    # Edges
    edge_tree = root.add("[bold yellow]Edges[/bold yellow]")
    for edge in g.edges:
        edge_tree.add(f"{edge.from_node} → {edge.to_node}")

    console.print(root)


# ── Spec Command ───────────────────────────────────────────────────


@main.command("spec")
def spec() -> None:
    """Output the Agent Protocol v0.1 specification."""
    spec_path = Path(__file__).parent.parent.parent / "spec" / "agent-protocol-v0.1.md"
    if spec_path.exists():
        console.print(spec_path.read_text(encoding="utf-8"))
    else:
        console.print("[red]Spec file not found.[/red]")
        console.print("[dim]Expected at: {0}[/dim]".format(spec_path))


# ── Display Helpers ────────────────────────────────────────────────


def _display_result(result, fmt: str, diff: bool) -> None:
    """Format and display deliberation result."""
    from .protocol import SynthesisStatus

    if fmt == "json":
        console.print_json(json.dumps(_result_to_dict(result), indent=2, ensure_ascii=False))
        return

    # Markdown output
    console.print("\n[bold cyan]╔══════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║   conclave v4 — Deliberation Report       ║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════╝[/bold cyan]")
    console.print(f"[dim]Prompt: {result.prompt[:100]}{'...' if len(result.prompt) > 100 else ''}[/dim]")
    console.print(
        f"[dim]{result.round_count} rounds · {result.provider_count} models · "
        f"{result.total_duration_ms / 1000:.1f}s[/dim]\n"
    )

    for i, round_ in enumerate(result.rounds):
        console.print(f"[bold]━━━ Round {i + 1}: {round_.round_type.value} ━━━[/bold]")
        for resp in round_.responses:
            status = "[green]✓[/green]" if resp.ok else f"[red]✗ {resp.error}[/red]"
            console.print(f"  [{resp.provider_name}] {status} ({resp.elapsed_ms / 1000:.1f}s)")
            if resp.ok:
                text = resp.text[:500] + ("..." if len(resp.text) > 500 else "")
                console.print(
                    Panel(text, title=f"{resp.provider_name} ({resp.model})", border_style="dim")
                )
        console.print()

    # Synthesis
    if result.synthesis and result.synthesis.status == SynthesisStatus.SUCCESS:
        syn = result.synthesis
        console.print(f"[bold green]━━━ Synthesis Report (Judge: {syn.judge_model}) ━━━[/bold green]")
        console.print(f"\n[bold]Summary:[/bold] {syn.executive_summary}")

        if syn.consensus:
            console.print(f"\n[bold]✅ Consensus ({len(syn.consensus)}):[/bold]")
            for c in syn.consensus:
                agreed = ", ".join(c.agreed_by)
                confidence = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(c.confidence, "")
                console.print(f"  {confidence} {c.point}  [dim]({agreed})[/dim]")

        if syn.divergences:
            console.print(f"\n[bold]🔀 Divergences ({len(syn.divergences)}):[/bold]")
            for d in syn.divergences:
                crit = "🔴" if d.critical else "🟡"
                console.print(f"  {crit} {d.point}")
                for name, pos in d.positions.items():
                    console.print(f"     [{name}]: {pos}")

        if syn.insights:
            console.print(f"\n[bold]💡 Insights ({len(syn.insights)}):[/bold]")
            for ins in syn.insights:
                console.print(f"  [{ins.provider_name}] {ins.category}: {ins.point}")

    if hasattr(result, 'failed_providers') and result.failed_providers:
        console.print(f"\n[red]⚠ Failed providers: {', '.join(result.failed_providers)}[/red]")


def _result_to_dict(result) -> dict:
    """Convert DeliberationResult to JSON-friendly dict."""
    rounds_data = []
    for r in result.rounds:
        rounds_data.append({
            "round_num": r.round_num,
            "round_type": r.round_type.value,
            "responses": [
                {
                    "provider": resp.provider_name,
                    "model": resp.model,
                    "text": resp.text[:2000],
                    "ok": resp.ok,
                    "error": resp.error,
                    "elapsed_ms": resp.elapsed_ms,
                }
                for resp in r.responses
            ],
        })
    return {
        "prompt": result.prompt,
        "rounds": rounds_data,
        "total_duration_ms": result.total_duration_ms,
        "provider_count": result.provider_count,
        "round_count": result.round_count,
        "synthesis": {
            "summary": result.synthesis.executive_summary if result.synthesis else "",
            "consensus_count": len(result.synthesis.consensus) if result.synthesis else 0,
            "divergence_count": len(result.synthesis.divergences) if result.synthesis else 0,
        } if result.synthesis else None,
    }


def _copy_to_clipboard(result) -> None:
    """Copy result to clipboard."""
    try:
        import pyperclip
        pyperclip.copy(json.dumps(_result_to_dict(result), indent=2, ensure_ascii=False))
        console.print("[green]✓[/green] Copied to clipboard")
    except ImportError:
        console.print("[yellow]pyperclip not installed — skipping clipboard[/yellow]")


# ── Config / Agent Helpers ─────────────────────────────────────────


def _get_config_path() -> Path:
    """Get the config file path."""
    return Path.home() / ".conclave" / "config.yaml"


def _load_config():
    """Load config from ~/.conclave/config.yaml.

    Returns a simple namespace or None if not found.
    """
    cfg_path = _get_config_path()
    if not cfg_path.exists():
        return None

    import yaml

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception:
        return None

    if data is None:
        return None

    # Return a simple namespace-like object
    from types import SimpleNamespace
    return SimpleNamespace(
        version=data.get("version", "4.0.0"),
        default_providers=data.get("default_providers", []),
        judge_provider=data.get("judge_provider", ""),
        default_rounds=data.get("default_rounds", 3),
        timeout=data.get("timeout", 180),
        max_cost_usd=data.get("max_cost_usd", 1.0),
        max_workers=data.get("max_workers", 8),
        cache_enabled=data.get("cache_enabled", False),
        cache_dir=data.get("cache_dir", "~/.conclave/cache"),
        providers=data.get("providers", {}),
    )


def _build_agents_from_config(
    config,
    provider_override: Optional[str] = None,
) -> tuple[dict, Optional[str]]:
    """Build agent registry from config.

    Args:
        config: Config namespace object.
        provider_override: Comma-separated provider names to use instead of defaults.

    Returns:
        Tuple of (agent_registry dict, judge_agent_id).
    """
    agent_registry: dict = {}
    judge_agent_id: Optional[str] = None

    # Determine which providers to use
    if provider_override:
        provider_names = [p.strip() for p in provider_override.split(",")]
    else:
        provider_names = getattr(config, "default_providers", [])

    providers_config = getattr(config, "providers", {})

    for name in provider_names:
        pconf = providers_config.get(name)
        if pconf is None:
            console.print(f"[yellow]Warning: Provider '{name}' not in config[/yellow]")
            continue

        try:
            agent = _create_agent_from_config(name, pconf)
            if agent:
                agent_registry[name] = agent
        except Exception as e:
            console.print(f"[yellow]Warning: Cannot create agent '{name}': {e}[/yellow]")

    # Judge
    judge_name = getattr(config, "judge_provider", "")
    if judge_name and judge_name in agent_registry:
        judge_agent_id = judge_name
    elif judge_name and judge_name in providers_config:
        try:
            agent = _create_agent_from_config(judge_name, providers_config[judge_name])
            if agent:
                agent_registry[judge_name] = agent
                judge_agent_id = judge_name
        except Exception:
            pass

    return agent_registry, judge_agent_id


def _create_agent_from_config(name: str, provider_conf: dict):
    """Create a V4 Agent from provider config dict.

    Tries to import the appropriate V4 provider class.
    """
    if isinstance(provider_conf, dict):
        provider_type = provider_conf.get("provider_type", "")
    else:
        provider_type = getattr(provider_conf, "provider_type", "")

    model = provider_conf.get("model", "") if isinstance(provider_conf, dict) else getattr(provider_conf, "model", "")
    api_key = provider_conf.get("api_key", "") if isinstance(provider_conf, dict) else getattr(provider_conf, "api_key", "")
    base_url = provider_conf.get("base_url", "") if isinstance(provider_conf, dict) else getattr(provider_conf, "base_url", "")

    # Expand env var references
    if api_key.startswith("${") and api_key.endswith("}"):
        import os
        env_var = api_key[2:-1]
        api_key = os.environ.get(env_var, "")

    # Try V4 providers first, then fall back to V3
    _provider_type = provider_type.lower()

    if _provider_type == "openai":
        try:
            from conclave.providers.openai import OpenAIAgent
            return OpenAIAgent(agent_id=name, model=model, api_key=api_key, base_url=base_url or None)
        except ImportError:
            pass
        # Fallback: try V3 providers
        try:
            from conclave.providers.openai import OpenAIProvider
            from conclave.transports.python import PythonAgent

            class _V3Adapter:
                def __init__(self, provider):
                    self._p = provider
                    self.agent_id = provider.name

                async def respond(self, messages, system_prompt=None):
                    from conclave.message import Message
                    text = "\n".join(m.text for m in messages if m.text)
                    import asyncio
                    loop = asyncio.get_running_loop()
                    resp = await loop.run_in_executor(
                        None, lambda: self._p.invoke(text, system_prompt, 180)
                    )
                    if resp.error:
                        return Message.error_message(
                            code=__import__('conclave.message', fromlist=['ErrorCode']).ErrorCode.NODE_FAILURE,
                            message=resp.error,
                            agent_id=self.agent_id,
                        )
                    return Message.text_message(
                        text=resp.text, role="agent", agent_id=self.agent_id, model=self._p.model
                    )

            provider = OpenAIProvider(
                name=name, model=model, api_key=api_key, role="participant"
            )
            return PythonAgent(_V3Adapter(provider))
        except ImportError:
            console.print(f"[red]Error: OpenAI provider not available for '{name}'[/red]")
            return None

    elif _provider_type == "anthropic":
        try:
            from conclave.providers.anthropic import AnthropicAgent
            return AnthropicAgent(agent_id=name, model=model, api_key=api_key, base_url=base_url or None)
        except ImportError:
            pass
        console.print(f"[red]Error: Anthropic provider not available for '{name}'[/red]")
        return None

    elif _provider_type == "deepseek":
        try:
            from conclave.providers.deepseek import DeepSeekAgent
            return DeepSeekAgent(agent_id=name, model=model, api_key=api_key, base_url=base_url or None)
        except ImportError:
            pass
        console.print(f"[red]Error: DeepSeek provider not available for '{name}'[/red]")
        return None

    elif _provider_type == "cli":
        try:
            from conclave.providers.cli import CLIAgent
            return CLIAgent(agent_id=name, model=model)
        except ImportError:
            pass
        console.print(f"[red]Error: CLI provider not available for '{name}'[/red]")
        return None

    else:
        console.print(f"[yellow]Warning: Unknown provider type '{provider_type}' for '{name}'[/yellow]")
        return None


def _create_engine(agent_registry: dict, judge_agent_id: Optional[str], config) -> "DeliberationEngine":
    """Create a DeliberationEngine from agent registry."""
    from .engine import DeliberationEngine

    return DeliberationEngine(
        agents=agent_registry,
        judge_agent_id=judge_agent_id,
        config=config,
    )


def _run_with_graph(engine: "DeliberationEngine", graph_name: str, prompt: str):
    """Execute a named graph and return a DeliberationResult."""
    import asyncio
    import time

    from .protocol import DeliberationResult

    t_start = time.monotonic()

    try:
        graph = engine.load_graph(graph_name)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)

    node_outputs = asyncio.run(engine.run_graph_with_prompt(graph, prompt))

    # Convert to DeliberationResult
    from .protocol import DeliberationRound, RoundType

    rounds = []
    for node_id, messages in node_outputs.items():
        rtype = RoundType.INITIAL
        if "critique" in node_id:
            rtype = RoundType.CRITIQUE
        elif "revise" in node_id:
            rtype = RoundType.REVISE

        round_obj = DeliberationRound.from_node_outputs(
            round_num=len(rounds) + 1,
            round_type=rtype,
            messages=messages,
        )
        rounds.append(round_obj)

    total_ms = int((time.monotonic() - t_start) * 1000)

    return DeliberationResult(
        prompt=prompt,
        rounds=rounds,
        total_duration_ms=total_ms,
        provider_count=len(engine.participant_ids),
        round_count=len(rounds),
    )


if __name__ == "__main__":
    main()
