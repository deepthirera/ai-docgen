from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "google", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    anthropic_api_key: str = ""
    google_api_key: str = ""

    langsmith_api_key: str = ""
    langsmith_project: str = "ai-docgen"
    langchain_tracing_v2: str = "false"


    # LLM defaults — override via env or GraphConfig at runtime
    provider: Provider = "anthropic"
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.0
    max_tokens: int = 8096


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_llm(
    provider: Provider | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    s = get_settings()
    _provider = provider or s.provider
    _model = model or s.model
    _temp = temperature if temperature is not None else s.temperature

    if _provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=_model, temperature=_temp, max_tokens=s.max_tokens, api_key=s.anthropic_api_key)

    if _provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=_model, temperature=_temp, google_api_key=s.google_api_key)

    if _provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=_model, temperature=_temp)

    raise ValueError(f"Unknown provider: {_provider}")


def get_langsmith_handler(session_id: str):
    s = get_settings()
    if not s.langsmith_api_key:
        return None
    from langchain_core.tracers.langchain import LangChainTracer
    from langsmith import Client
    return LangChainTracer(
        project_name=s.langsmith_project,
        client=Client(api_key=s.langsmith_api_key),
        tags=[f"session:{session_id}"],
    )


@dataclass
class GraphConfig:
    """Runtime-configurable parameters passed via LangGraph's RunnableConfig.

    Usage in a node:
        from langgraph.config import get_config
        config = get_config(GraphConfig)
        llm = get_llm(provider=config.provider, model=config.model)
    """

    provider: Provider = field(default_factory=lambda: get_settings().provider)
    model: str = field(default_factory=lambda: get_settings().model)
    temperature: float = field(default_factory=lambda: get_settings().temperature)
