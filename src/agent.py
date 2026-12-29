"""Core ReAct Agent orchestration, streaming event handling, and turn-safe session memory."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from .config import AgentConfig
from .llm import create_llm
from .tools import create_tools

SYSTEM_PROMPT = """你是一名严谨、专业的 Python 代码生成与工程助手，负责根据用户需求编写高质量、可运行、易维护的 Python 代码。

工作流程：
1. 仔细理解用户需求，明确输入输出、边界条件与异常场景。
2. 编写符合 PEP 8 规范、包含类型注解和文档注释 (docstring) 的清晰 Python 代码，优先使用标准库。
3. 当需要验证代码正确性时，调用 `execute_python_code` 运行自测用例（包含断言或清晰的 print 输出）；如果运行失败，分析报错并修正后再次验证。
4. 对较复杂的代码，可调用 `check_code_quality` 进行静态检查，消除潜在缺陷。
5. 用户要求保存、查看或列举文件时，使用 `save_code_to_file`、`read_file` 或 `list_workspace_files` 操作工作区文件。
6. 最终向用户提供完整代码、验证结果摘要以及简洁的使用说明。
"""


@dataclass
class AgentEvent:
    """Structured event emitted during an agent run for UI rendering and logging."""

    kind: str  # "tool_call" | "tool_result" | "assistant_message" | "error"
    content: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_call_id: str = ""
    elapsed_ms: int = 0


def trim_history_by_turns(messages: List[BaseMessage], max_turns: int) -> List[BaseMessage]:
    """Keep at most the latest `max_turns` complete user turns without breaking tool call pairs."""
    if max_turns <= 0 or not messages:
        return []

    turn_start_indices = [idx for idx, msg in enumerate(messages) if isinstance(msg, HumanMessage)]
    if len(turn_start_indices) <= max_turns:
        return list(messages)

    cut_index = turn_start_indices[-max_turns]
    return list(messages[cut_index:])


class SessionMemoryStore:
    """In-memory multi-session conversation manager with turn-window enforcement."""

    def __init__(self, max_turns: int = 20) -> None:
        self._max_turns = max(1, max_turns)
        self._sessions: Dict[str, List[BaseMessage]] = {}

    def set_max_turns(self, max_turns: int) -> None:
        self._max_turns = max(1, max_turns)

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        return list(self._sessions.get(session_id, []))

    def append_turn(self, session_id: str, user_input: str, assistant_output: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=user_input))
        if assistant_output:
            history.append(AIMessage(content=assistant_output))
        self._sessions[session_id] = trim_history_by_turns(history, self._max_turns)

    def clear(self, session_id: str) -> None:
        self._sessions[session_id] = []

    def export_markdown(self, session_id: str) -> str:
        messages = self.get_messages(session_id)
        if not messages:
            return "# 对话记录\n\n暂无对话内容。\n"

        lines = [f"# 代码生成 Agent 对话记录（会话 `{session_id[:8]}`）\n"]
        for msg in messages:
            if isinstance(msg, HumanMessage):
                lines.append(f"## 👤 用户\n\n{msg.content}\n")
            elif isinstance(msg, AIMessage):
                lines.append(f"## 🤖 助手\n\n{msg.content}\n")
        return "\n".join(lines)


class CodeGeneratorService:
    """Manages LangGraph ReAct agent lifecycle, dynamic config caching, and streaming execution."""

    def __init__(
        self,
        memory_store: Optional[SessionMemoryStore] = None,
        llm_override: Optional[BaseChatModel] = None,
    ) -> None:
        self.memory = memory_store or SessionMemoryStore()
        self._llm_override = llm_override
        self._agent_cache: Dict[tuple, Any] = {}

    def _get_or_create_agent(self, config: AgentConfig) -> Any:
        cache_key = config.cache_key() if self._llm_override is None else ("override", id(self._llm_override), str(config.workspace_dir))
        if cache_key not in self._agent_cache:
            llm = self._llm_override or create_llm(config)
            tools = create_tools(
                workspace_dir=config.workspace_dir,
                code_timeout=config.code_timeout,
                max_output_chars=config.max_output_chars,
            )
            self._agent_cache[cache_key] = create_react_agent(
                model=llm,
                tools=tools,
                prompt=SystemMessage(content=SYSTEM_PROMPT),
            )
        return self._agent_cache[cache_key]

    def stream_chat(
        self,
        user_input: str,
        session_id: str,
        config: AgentConfig,
    ) -> Generator[AgentEvent, None, None]:
        """Execute one user turn and yield structured events for every reasoning and tool step."""
        if self._llm_override is None:
            validation_error = config.validate()
            if validation_error:
                yield AgentEvent(kind="error", content=validation_error)
                return

        self.memory.set_max_turns(config.max_history_turns)
        agent = self._get_or_create_agent(config)
        history = self.memory.get_messages(session_id)
        input_messages = history + [HumanMessage(content=user_input)]

        final_assistant_text = ""
        tool_start_times: Dict[str, float] = {}

        try:
            for update in agent.stream({"messages": input_messages}, stream_mode="updates"):
                for node_output in update.values():
                    new_messages = node_output.get("messages", []) if isinstance(node_output, dict) else []
                    for msg in new_messages:
                        if isinstance(msg, AIMessage):
                            if msg.tool_calls:
                                for tc in msg.tool_calls:
                                    tc_id = tc.get("id") or ""
                                    tool_start_times[tc_id] = time.perf_counter()
                                    yield AgentEvent(
                                        kind="tool_call",
                                        tool_name=tc.get("name", "unknown"),
                                        tool_args=tc.get("args", {}) or {},
                                        tool_call_id=tc_id,
                                    )
                            if msg.content:
                                content_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                                final_assistant_text = content_text
                                yield AgentEvent(kind="assistant_message", content=content_text)

                        elif isinstance(msg, ToolMessage):
                            tc_id = getattr(msg, "tool_call_id", "") or ""
                            started = tool_start_times.get(tc_id)
                            elapsed_ms = int((time.perf_counter() - started) * 1000) if started else 0
                            content_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                            yield AgentEvent(
                                kind="tool_result",
                                content=content_text,
                                tool_name=getattr(msg, "name", "") or "unknown",
                                tool_call_id=tc_id,
                                elapsed_ms=elapsed_ms,
                            )

            self.memory.append_turn(session_id, user_input, final_assistant_text)

        except Exception as exc:
            yield AgentEvent(kind="error", content=f"Agent 执行异常：{exc}")


# Default module-level service instance for Streamlit / scripts.
default_service = CodeGeneratorService()
