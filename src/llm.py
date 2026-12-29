"""LLM factory module compatible with OpenAI-protocol providers."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from .config import AgentConfig


def create_llm(config: AgentConfig) -> ChatOpenAI:
    """Create a configured ChatOpenAI instance."""
    return ChatOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
        temperature=config.temperature,
        timeout=config.request_timeout,
        max_retries=config.max_retry,
    )
