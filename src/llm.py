"""LLM factory module compatible with OpenAI-protocol providers."""

from __future__ import annotations

from typing import Tuple

from langchain_openai import ChatOpenAI

from .config import AgentConfig

# Explicitly request gzip/deflate to avoid httpx + brotli/zstd decompressor version conflicts
# (e.g., `Decompressor.decompress() got an unexpected keyword argument 'output_buffer_limit'`)
SAFE_HTTP_HEADERS = {"Accept-Encoding": "gzip, deflate"}


def create_llm(config: AgentConfig) -> ChatOpenAI:
    """Create a configured ChatOpenAI instance."""
    return ChatOpenAI(
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
        temperature=config.temperature,
        timeout=config.request_timeout,
        max_retries=config.max_retry,
        default_headers=SAFE_HTTP_HEADERS,
    )


def test_llm_connection(config: AgentConfig) -> Tuple[bool, str]:
    """Send a minimal ping request to verify API key, Base URL, and model availability."""
    err = config.validate()
    if err:
        return False, err
    try:
        llm = create_llm(config)
        resp = llm.invoke("请只回复 OK")
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return True, f"连接成功！模型 `{config.llm_model}` 响应：{text.strip()[:40]}"
    except Exception as exc:
        return False, f"连接失败：{exc}"
