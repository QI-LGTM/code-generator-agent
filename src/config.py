"""Configuration management and multi-provider presets for the Code Generator Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE_DIR = PROJECT_ROOT / "output"

# Provider presets: name -> (default_base_url, recommended_models)
PROVIDER_PRESETS: Dict[str, Tuple[str, List[str]]] = {
    "DeepSeek": ("https://api.deepseek.com", ["deepseek-chat", "deepseek-reasoner"]),
    "智谱 GLM": ("https://open.bigmodel.cn/api/paas/v4/", ["glm-4-flash", "glm-4-plus", "glm-4-air"]),
    "通义千问 (DashScope)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", ["qwen-plus", "qwen-max", "qwen-turbo"]),
    "Moonshot (Kimi)": ("https://api.moonshot.cn/v1", ["moonshot-v1-8k", "moonshot-v1-32k"]),
    "硅基流动 (SiliconFlow)": ("https://api.siliconflow.cn/v1", ["deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-Coder-32B-Instruct"]),
    "OpenAI": ("https://api.openai.com/v1", ["gpt-4o-mini", "gpt-4o"]),
    "自定义 (OpenAI 兼容)": ("", []),
}


def detect_provider_preset(base_url: str) -> str:
    """Detect the matching provider preset name from a Base URL."""
    url = (base_url or "").strip().lower()
    if "deepseek.com" in url:
        return "DeepSeek"
    if "bigmodel.cn" in url:
        return "智谱 GLM"
    if "dashscope.aliyuncs.com" in url:
        return "通义千问 (DashScope)"
    if "moonshot.cn" in url:
        return "Moonshot (Kimi)"
    if "siliconflow.cn" in url:
        return "硅基流动 (SiliconFlow)"
    if "api.openai.com" in url:
        return "OpenAI"
    return "自定义 (OpenAI 兼容)"


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _parse_float(name: str, default: float, minimum: float = 0.0, maximum: float = 2.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return min(maximum, max(minimum, float(raw)))
    except ValueError:
        return default


@dataclass(frozen=True)
class AgentConfig:
    """Immutable runtime configuration for the agent and its tools."""

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    temperature: float = 0.1
    max_retry: int = 3
    request_timeout: int = 60
    code_timeout: int = 10
    max_history_turns: int = 20
    max_output_chars: int = 8000
    workspace_dir: Path = field(default_factory=lambda: DEFAULT_WORKSPACE_DIR)

    @classmethod
    def from_env(cls, env_path: Optional[Path] = None) -> "AgentConfig":
        """Load configuration from environment variables and optional .env file."""
        load_dotenv(dotenv_path=env_path, override=False)
        workspace_env = os.getenv("WORKSPACE_DIR", "").strip()
        workspace_dir = Path(workspace_env) if workspace_env else DEFAULT_WORKSPACE_DIR
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com").strip(),
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            temperature=_parse_float("LLM_TEMPERATURE", 0.1),
            max_retry=_parse_int("LLM_MAX_RETRY", 3, minimum=0),
            request_timeout=_parse_int("LLM_REQUEST_TIMEOUT", 60, minimum=5),
            code_timeout=_parse_int("CODE_TIMEOUT", 10, minimum=1),
            max_history_turns=_parse_int("MAX_HISTORY_TURNS", 20, minimum=1),
            max_output_chars=_parse_int("MAX_OUTPUT_CHARS", 8000, minimum=256),
            workspace_dir=workspace_dir,
        )

    def validate(self) -> Optional[str]:
        """Return a user-friendly error message if configuration is invalid, else None."""
        if not self.llm_api_key or self.llm_api_key == "your_api_key_here":
            return "未配置有效的 LLM_API_KEY，请在左侧栏填入 API 密钥或在 .env 文件中配置。"
        if not self.llm_base_url:
            return "未配置 LLM_BASE_URL。"
        if not self.llm_model:
            return "未配置 LLM_MODEL。"
        return None

    def cache_key(self) -> tuple:
        """Hashable key identifying an agent configuration."""
        return (
            self.llm_api_key,
            self.llm_base_url,
            self.llm_model,
            self.temperature,
            self.max_retry,
            self.request_timeout,
            self.code_timeout,
            self.max_output_chars,
            str(self.workspace_dir.resolve()),
        )
