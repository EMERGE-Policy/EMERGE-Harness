"""Configuration schema using Pydantic."""

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel
from pydantic_settings import BaseSettings


class Base(BaseModel):
    """Base model that accepts both camelCase and snake_case keys."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class AgentDefaults(Base):
    """Default agent configuration."""

    workspace: str = "~/.Emerge/workspace"
    model_config = ConfigDict(extra="forbid")
    model: str = ""
    provider: Literal["openai", "anthropic"] = "openai"
    stream_mode: Literal["auto", "on", "off"] = "auto"
    max_tokens: int = Field(default=8192, gt=0)
    context_window_tokens: int = Field(default=65_536, gt=0)
    max_tool_iterations: int = Field(default=40, gt=0)
    # Deprecated compatibility field: accepted from old configs but ignored at runtime.
    memory_window: int | None = Field(default=None, exclude=True)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = (
        "medium"
    )

    @property
    def should_warn_deprecated_memory_window(self) -> bool:
        """Return True when old memoryWindow is present without contextWindowTokens."""
        return (
            self.memory_window is not None and "context_window_tokens" not in self.model_fields_set
        )


class AgentsConfig(Base):
    """Agent configuration."""

    defaults: AgentDefaults = Field(default_factory=AgentDefaults)


class ModelServicesConfig(Base):
    """Local model-service discovery settings."""

    host: str = "127.0.0.1"
    start_port: int = 8000
    end_port: int = 8099
    concurrency: int = 16
    connect_timeout: float = 0.5
    endpoint_timeout: float = 2
    scan_timeout: float = 15

    def discovery_config(self):
        from external_model_server.model_service.discovery import DiscoveryConfig

        return DiscoveryConfig(**self.model_dump())

    @model_validator(mode="after")
    def validate_discovery(self):
        self.discovery_config()
        return self


class ObjectLocationSubagentConfig(Base):
    """Runtime settings for the Object Location Subagent."""

    timeout: float = 120.0
    max_iterations: int = 8
    point_conf_threshold: float = 0.3
    min_points: int = 80
    bbox_padding_pixels: int = 4
    view_center_tolerance_m: float = Field(default=0.08, gt=0.0)
    ray_consensus_tolerance_m: float = Field(default=0.02, gt=0.0)
    min_consistent_views: int = Field(default=2, ge=1)


class TaskVerificationSubagentConfig(Base):
    """Runtime settings for the Task Verification Subagent."""

    max_iterations: int = Field(default=2, ge=1)


class VisualMonitorConfig(Base):
    """Settings for the always-on visual interrupt monitor."""

    enabled: bool = True
    poll_interval_seconds: float = Field(default=0.5, gt=0.0)
    # None means no limit: a slow model must not void a monitor check.
    verification_timeout_seconds: float | None = Field(default=None, gt=0.0)
    confirmations: int = Field(default=1, ge=1)


class DataReviewConfig(Base):
    """Settings for the data reviewer; active only while a driver collects clips."""

    enabled: bool = True
    poll_interval_seconds: float = Field(default=1.0, gt=0.0)
    max_concurrency: int = Field(default=2, ge=1)
    sample_frames: int = Field(default=6, ge=2)
    review_timeout_seconds: float = Field(default=180.0, gt=0.0)
    max_review_attempts: int = Field(default=2, ge=1)
    close_phase_timeout_seconds: float = Field(default=30.0, gt=0.0)
    drain_timeout_seconds: float = Field(default=900.0, gt=0.0)


class ProviderConfig(Base):
    """LLM provider configuration."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    api_key: str = Field(default="", repr=False)
    api_base: str
    extra_headers: dict[str, str] | None = Field(default=None, repr=False)
    timeout: float = Field(default=120.0, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)


class OpenAIConfig(ProviderConfig):
    api_base: str = "https://api.openai.com/v1"
    api_mode: Literal["responses", "chat_completions"] = "responses"
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = None


class ThinkingConfig(Base):
    model_config = ConfigDict(extra="forbid")
    type: Literal["adaptive", "enabled", "disabled"] = "adaptive"
    budget_tokens: int | None = Field(default=None, ge=1024)

    @model_validator(mode="after")
    def validate_budget(self):
        if self.type == "enabled" and self.budget_tokens is None:
            raise ValueError("thinking.type=enabled requires budgetTokens")
        if self.type != "enabled" and self.budget_tokens is not None:
            raise ValueError("budgetTokens is only valid with thinking.type=enabled")
        return self


class AnthropicConfig(ProviderConfig):
    api_base: str = "https://api.anthropic.com"
    temperature: float | None = Field(default=None, ge=0, le=1)
    thinking: ThinkingConfig = Field(default_factory=ThinkingConfig)


class ProvidersConfig(Base):
    """Configuration for LLM providers."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    anthropic: AnthropicConfig = Field(default_factory=AnthropicConfig)


class ExecToolConfig(Base):
    """Shell exec tool configuration."""

    timeout: int = 60
    path_append: str = ""


class ToolsConfig(Base):
    """Tools configuration."""

    exec: ExecToolConfig = Field(default_factory=ExecToolConfig)
    restrict_to_workspace: bool = False  # If true, restrict all tool access to workspace directory


class Config(BaseSettings):
    """Root configuration for Emerge."""

    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    visual_monitor: VisualMonitorConfig = Field(default_factory=VisualMonitorConfig)
    data_review: DataReviewConfig = Field(
        default_factory=DataReviewConfig,
        validation_alias=AliasChoices("data_review", "dataReview"),
        serialization_alias="dataReview",
    )
    model_services: ModelServicesConfig = Field(
        default_factory=ModelServicesConfig,
        validation_alias=AliasChoices("model_services", "modelServices"),
        serialization_alias="modelServices",
    )
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    @model_validator(mode="before")
    @classmethod
    def reject_subagent_overrides(cls, data):
        if isinstance(data, dict) and "subagents" in data:
            raise ValueError(
                "Remove subagents from config; all specialists inherit agents.defaults"
            )
        return data

    @property
    def workspace_path(self) -> Path:
        """Get expanded agent workspace path."""
        return Path(self.agents.defaults.workspace).expanduser()

    def get_provider(self, model: str | None = None) -> ProviderConfig:
        return getattr(self.providers, self.agents.defaults.provider)

    def get_provider_name(self, model: str | None = None) -> str:
        return self.agents.defaults.provider

    def get_api_key(self, model: str | None = None) -> str:
        return self.get_provider().api_key

    def get_api_base(self, model: str | None = None) -> str:
        return self.get_provider().api_base

    model_config = ConfigDict(
        env_prefix="Emerge_", env_nested_delimiter="__", populate_by_name=True, hide_input_in_errors=True
    )
