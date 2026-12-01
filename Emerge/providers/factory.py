"""Build one stateless SDK adapter shared by the main agent and specialists."""

from Emerge.config.schema import Config
from Emerge.providers.base import GenerationSettings, LLMProvider


def create_provider(config: Config, *, model: str | None = None) -> LLMProvider:
    name = config.agents.defaults.provider
    settings = config.get_provider()
    selected_model = model or config.agents.defaults.model
    if not selected_model.strip():
        raise ValueError("agents.defaults.model must be configured")
    if not settings.api_key.strip():
        raise ValueError(f"providers.{name}.apiKey must be configured")
    if name == "openai":
        from Emerge.providers.openai_provider import (
            OpenAIChatCompletionsProvider,
            OpenAIResponsesProvider,
        )

        cls = (
            OpenAIResponsesProvider
            if settings.api_mode == "responses"
            else OpenAIChatCompletionsProvider
        )
    else:
        from Emerge.providers.anthropic_provider import AnthropicProvider

        cls = AnthropicProvider
    provider = cls(settings, selected_model)
    provider.generation = GenerationSettings(
        temperature=settings.temperature,
        max_tokens=config.agents.defaults.max_tokens,
        reasoning_effort=config.agents.defaults.reasoning_effort,
    )
    provider.stream_mode = config.agents.defaults.stream_mode
    return provider
