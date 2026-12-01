"""The two supported wire protocols; model names never select credentials."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    label: str
    default_api_base: str


PROVIDERS = (
    ProviderSpec("openai", "OpenAI", "https://api.openai.com/v1"),
    ProviderSpec("anthropic", "Anthropic", "https://api.anthropic.com"),
)


def find_by_name(name: str) -> ProviderSpec | None:
    return next((spec for spec in PROVIDERS if spec.name == name), None)
