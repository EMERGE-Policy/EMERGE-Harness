"""Inspect workspace and API configuration without exposing credentials."""

import typer
from rich.console import Console

from Emerge import __logo__

app = typer.Typer(help="Configuration and provider management")
console = Console()
workspace_app = typer.Typer(help="Inspect the Emerge workspace")
provider_app = typer.Typer(help="Inspect the configured model APIs")
app.add_typer(workspace_app, name="workspace")
app.add_typer(provider_app, name="provider")


@workspace_app.command("status")
@provider_app.command("status")
def workspace_status() -> None:
    from Emerge.config.loader import get_config_path, load_config
    from Emerge.providers.registry import PROVIDERS

    config = load_config()
    console.print(f"{__logo__} Emerge Workspace")
    console.print(f"Config: {get_config_path()}")
    console.print(f"Workspace: {config.workspace_path}")
    console.print(
        f"Provider: {config.agents.defaults.provider}; model: {config.agents.defaults.model or '(not set)'}"
    )
    console.print(
        f"Streaming: {config.agents.defaults.stream_mode}; reasoning: {config.agents.defaults.reasoning_effort}"
    )
    for spec in PROVIDERS:
        settings = getattr(config.providers, spec.name)
        console.print(f"{spec.label}: {'configured' if settings.api_key else 'key not set'}")
