"""First-run configuration shared by the terminal and browser interfaces."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, ValidationError

from Emerge.config.loader import get_config_path
from Emerge.config.schema import Base, Config
from Emerge.providers.registry import PROVIDERS
from Emerge.runtime.storage import atomic_json


class SetupField(Base):
    name: Literal["model", "api_base", "api_key", "api_mode"]
    title: str
    description: str
    default: str = ""
    required: bool = False
    password: bool = False


class SetupProvider(Base):
    name: str
    label: str
    category: str = "API"
    fields: list[SetupField]


class SetupStatus(Base):
    required: bool
    provider: str
    providers: list[SetupProvider]


class SetupValues(Base):
    provider: Literal["openai", "anthropic"]
    model: str
    api_base: str = ""
    api_key: SecretStr = SecretStr("")
    api_mode: Literal["responses", "chat_completions"] = "responses"


def load_setup(config: str | Path | None = None) -> tuple[Path, Config]:
    path = (Path(config) if config else get_config_path()).expanduser().resolve()
    try:
        settings = (
            Config.model_validate_json(path.read_text(encoding="utf-8"))
            if path.exists()
            else Config()
        )
    except ValidationError:
        raise ValueError(
            f"Invalid config: {path}. Use providers.openai/anthropic and remove subagents; see dev/agent.example.json."
        ) from None
    return path, settings


def describe_setup(settings: Config, path: Path, model: str | None = None) -> SetupStatus:
    selected_model = model or settings.agents.defaults.model
    selected = settings.agents.defaults.provider
    providers = []
    for spec in PROVIDERS:
        provider = getattr(settings.providers, spec.name)
        fields = [
            SetupField(
                name="model",
                title="Model",
                description="Enter the model ID accepted by your API (image input and tool calling required).",
                default=selected_model if spec.name == selected else "",
                required=True,
            ),
            SetupField(
                name="api_base",
                title="API address",
                description="Leave blank for the official API address.",
                default=provider.api_base,
            ),
            SetupField(
                name="api_key",
                title="API key",
                description="Input is hidden. Leave blank to keep an existing key."
                if provider.api_key
                else "Paste your API key. Input is hidden.",
                required=not bool(provider.api_key),
                password=True,
            ),
        ]
        if spec.name == "openai":
            fields.append(
                SetupField(
                    name="api_mode",
                    title="OpenAI API mode",
                    description="responses or chat_completions",
                    default=provider.api_mode,
                    required=True,
                )
            )
        providers.append(SetupProvider(name=spec.name, label=spec.label, fields=fields))
    return SetupStatus(
        required=not path.exists()
        or not selected_model.strip()
        or not settings.get_provider().api_key.strip(),
        provider=selected,
        providers=providers,
    )


def complete_setup(
    settings: Config, path: Path, values: SetupValues, *, workspace: str | None = None
) -> Config:
    if not values.model.strip():
        raise ValueError("Model is required")
    updated = settings.model_copy(deep=True)
    updated.agents.defaults.provider = values.provider
    updated.agents.defaults.model = values.model.strip()
    target = updated.get_provider()
    if values.api_base.strip():
        target.api_base = values.api_base.strip()
    if values.api_key.get_secret_value().strip():
        target.api_key = values.api_key.get_secret_value().strip()
    if not target.api_key:
        raise ValueError("API key is required")
    if values.provider == "openai":
        target.api_mode = values.api_mode
    if workspace:
        updated.agents.defaults.workspace = str(Path(workspace).expanduser().resolve())
    updated = Config.model_validate(updated.model_dump())
    atomic_json(path, updated.model_dump(by_alias=True))
    return updated
