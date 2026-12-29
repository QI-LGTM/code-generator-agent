"""Core ReAct Agent orchestration, telemetry tracking, streaming events, and turn-safe memory."""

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

SYSTEM_PROMPT = """你是一名资深 Python 软件工程与 TDD 实践专家，负责根据用户需求编写高质量、经过充分验证的 Python 代码或微型多文件工程。

工作流程：
1. 仔细拆解用户需求，明确输入输出、边界条件与异常场景。
2. 编写符合 PEP 8 规范、包含完整类型注解与文档注释 (docstring) 的清晰 Python 代码，优先使用标准库。
3. 验证策略：
   - 对算法、函数、类实现，优先调用 `run_pytest_tests` 编写并运行包含正常用例、边界用例与异常用例的 `pytest` 单元测试；若测试失败，分析报错并自愈修复直到全部通过。
   - 对脚本演示或快速校验，可调用 `execute_python_code` 验证运行输出。
   - 必要时调用 `check_code_quality` 进行 AST 静态质量扫描。
4. 多文件工程支持：当用户要求生成小型项目（如含 `models.py`、`service.py`、`test_*.py`、`README.md`）时，使用 `save_code_to_file` 按清晰的子目录结构逐文件保存。
5. 最终向用户呈现完整代码/工程结构、测试验证结果摘要及简洁使用方式。
"""


@dataclass
class AgentEvent:
    """Structured event emitted during an agent run for UI rendering and telemetry."""

    kind: str  # "tool_call" | "tool_result" | "assistant_message" | "metrics" | "error"
    content: str = ""
    tool_name: str = ""
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_call_id: str = ""
    elapsed_ms: int = 0
    metrics: Dict[str, Any] = field(default_factory=dict)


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
    """Manages LangGraph ReAct agent lifecycle, dynamic config caching, telemetry, and streaming."""

    def __init__(
        self,
        memory_store: Optional[SessionMemoryStore] = None,
        llm_override: Optional[BaseChatModel] = None,
    ) -> None:
        self.memory = memory_store or SessionMemoryStore()
        self._llm_override = llm_override
        self._agent_cache: Dict[tuple, Any] = {}

    def _get_or_create_agent(self, config: AgentConfig) -> Any:
        cache_key = (
            config.cache_key()
            if self._llm_override is None
            else ("override", id(self._llm_override), str(config.workspace_dir))
        )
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
        """Execute one user turn and yield structured events + final turn telemetry metrics."""
        if self._llm_override is None:
            validation_error = config.validate()
            if validation_error:
                yield AgentEvent(kind="error", content=validation_error)
                return

        self.memory.set_max_turns(config.max_history_turns)
        agent = self._get_or_create_agent(config)
        history = self.memory.get_messages(session_id)
        input_messages = history + [HumanMessage(content=user_input)]

        turn_started = time.perf_counter()
        final_assistant_text = ""
        tool_start_times: Dict[str, float] = {}
        tool_calls_count = 0
        total_tool_ms = 0
        llm_steps = 0
        input_tokens = 0
        output_tokens = 0

        try:
            for update in agent.stream({"messages": input_messages}, stream_mode="updates"):
                for node_output in update.values():
                    new_messages = node_output.get("messages", []) if isinstance(node_output, dict) else []
                    for msg in new_messages:
                        if isinstance(msg, AIMessage):
                            llm_steps += 1
                            usage = getattr(msg, "usage_metadata", None)
                            if isinstance(usage, dict):
                                input_tokens += int(usage.get("input_tokens", 0) or 0)
                                output_tokens += int(usage.get("output_tokens", 0) or 0)

                            if msg.tool_calls:
                                for tc in msg.tool_calls:
                                    tool_calls_count += 1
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
                            total_tool_ms += elapsed_ms
                            content_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                            yield AgentEvent(
                                kind="tool_result",
                                content=content_text,
                                tool_name=getattr(msg, "name", "") or "unknown",
                                tool_call_id=tc_id,
                                elapsed_ms=elapsed_ms,
                            )

            self.memory.append_turn(session_id, user_input, final_assistant_text)

            total_turn_ms = int((time.perf_counter() - turn_started) * 1000)
            total_tokens = input_tokens + output_tokens
            yield AgentEvent(
                kind="metrics",
                metrics={
                    "llm_steps": llm_steps,
                    "tool_calls_count": tool_calls_count,
                    "total_tool_ms": total_tool_ms,
                    "total_turn_ms": total_turn_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                },
            )

        except Exception as exc:
            yield AgentEvent(kind="error", content=f"Agent 执行异常：{exc}")


default_service = CodeGeneratorService()
