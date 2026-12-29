"""Core ReAct Agent orchestration, rollback memory, cooperative cancellation, and background task runner."""

from __future__ import annotations

import threading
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
   - **语言规范（强制）**：生成代码中的所有行内注释、函数/类文档字符串 (docstring)、测试函数说明以及报错/输出提示文本，**必须全部使用简体中文**，禁止使用英文注释，避免阅读障碍。
3. 验证策略：
   - 对算法、函数、类实现，优先调用 `run_pytest_tests` 编写并运行包含正常用例、边界用例与异常用例的 `pytest` 单元测试；若测试失败，分析报错并自愈修复直到全部通过。
   - 对脚本演示或快速校验，可调用 `execute_python_code` 验证运行输出。
   - 必要时调用 `check_code_quality` 进行 AST 静态质量扫描。
4. 多文件工程支持：当用户要求生成小型项目（如含 `models.py`、`service.py`、`test_*.py`、`README.md`）时，使用 `save_code_to_file` 按清晰的子目录结构逐文件保存。
5. 如果用户输入中包含“中断补充说明”，请充分吸收之前已完成的探索/代码进展与用户新补充的要求，避免无意义的重复劳动。
6. 最终向用户呈现完整代码/工程结构、测试验证结果摘要及简洁使用方式。
"""


@dataclass
class AgentEvent:
    """Structured event emitted during an agent run for UI rendering and telemetry."""

    kind: str  # "tool_call" | "tool_result" | "assistant_message" | "metrics" | "cancelled" | "error"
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
    """In-memory multi-session conversation manager supporting turn-window trimming and rollback."""

    def __init__(self, max_turns: int = 20) -> None:
        self._max_turns = max(1, max_turns)
        self._sessions: Dict[str, List[BaseMessage]] = {}

    def set_max_turns(self, max_turns: int) -> None:
        self._max_turns = max(1, max_turns)

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        return list(self._sessions.get(session_id, []))

    def turn_count(self, session_id: str) -> int:
        return sum(1 for msg in self._sessions.get(session_id, []) if isinstance(msg, HumanMessage))

    def append_turn(self, session_id: str, user_input: str, assistant_output: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=user_input))
        if assistant_output:
            history.append(AIMessage(content=assistant_output))
        self._sessions[session_id] = trim_history_by_turns(history, self._max_turns)

    def rollback_to_turn(self, session_id: str, turn_index: int) -> Optional[str]:
        """Roll back session memory to strictly before `turn_index` (0-indexed).

        Returns the user prompt text of the rolled-back turn if found, so the UI can
        restore or retry it without forcing the user to copy-paste.
        """
        history = self._sessions.get(session_id, [])
        human_indices = [idx for idx, msg in enumerate(history) if isinstance(msg, HumanMessage)]
        if turn_index < 0 or turn_index >= len(human_indices):
            return None

        cut_pos = human_indices[turn_index]
        rolled_back_prompt = str(history[cut_pos].content)
        self._sessions[session_id] = history[:cut_pos]
        return rolled_back_prompt

    def pop_last_turn(self, session_id: str) -> Optional[str]:
        """Roll back the most recent turn and return its user prompt."""
        count = self.turn_count(session_id)
        if count == 0:
            return None
        return self.rollback_to_turn(session_id, count - 1)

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
    """Manages LangGraph ReAct agent lifecycle, dynamic config caching, telemetry, and cancellation."""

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
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[AgentEvent, None, None]:
        """Execute one user turn with cooperative cancellation and structured telemetry."""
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
                if cancel_event is not None and cancel_event.is_set():
                    yield AgentEvent(
                        kind="cancelled",
                        content="任务已由用户中断，已保留当前已完成的推理与工具结果，可补充信息后继续。",
                    )
                    return

                for node_output in update.values():
                    new_messages = node_output.get("messages", []) if isinstance(node_output, dict) else []
                    for msg in new_messages:
                        if cancel_event is not None and cancel_event.is_set():
                            yield AgentEvent(
                                kind="cancelled",
                                content="任务已由用户中断，已保留当前已完成的推理与工具结果，可补充信息后继续。",
                            )
                            return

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
            yield AgentEvent(
                kind="metrics",
                metrics={
                    "llm_steps": llm_steps,
                    "tool_calls_count": tool_calls_count,
                    "total_tool_ms": total_tool_ms,
                    "total_turn_ms": total_turn_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                },
            )

        except Exception as exc:
            yield AgentEvent(kind="error", content=f"Agent 执行异常：{exc}")


class AgentTaskRunner:
    """Thread-safe background task runner enabling live progress polling and instant user interruption."""

    def __init__(
        self,
        service: CodeGeneratorService,
        user_input: str,
        session_id: str,
        config: AgentConfig,
    ) -> None:
        self.service = service
        self.user_input = user_input
        self.session_id = session_id
        self.config = config
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._status: str = "running"  # "running" | "completed" | "cancelled" | "error"
        self._tool_map: Dict[str, Dict[str, Any]] = {}
        self._tool_order: List[str] = []
        self._assistant_text: str = ""
        self._error_text: str = ""
        self._metrics: Dict[str, Any] = {}
        self._started_at: float = time.perf_counter()
        self._thread = threading.Thread(target=self._run_worker, daemon=True)

    def start(self) -> "AgentTaskRunner":
        self._thread.start()
        return self

    def request_cancel(self) -> None:
        """Signal the worker to stop cleanly and immediately flip UI status to cancelled."""
        self.cancel_event.set()
        with self._lock:
            if self._status == "running":
                self._status = "cancelled"

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout=timeout)

    def snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of current task state for UI rendering."""
        with self._lock:
            ordered_tools = [dict(self._tool_map[k]) for k in self._tool_order]
            elapsed_ms = int((time.perf_counter() - self._started_at) * 1000)
            return {
                "status": self._status,
                "user_input": self.user_input,
                "tool_calls": ordered_tools,
                "assistant_text": self._assistant_text,
                "error_text": self._error_text,
                "metrics": dict(self._metrics),
                "elapsed_ms": elapsed_ms,
            }

    def build_supplement_prompt(self, supplement: str) -> str:
        """Compose a continuation prompt combining original intent, completed partial steps, and user supplement."""
        snap = self.snapshot()
        parts = [f"【原始任务指令】\n{snap['user_input']}"]
        if snap["tool_calls"]:
            tool_lines = []
            for tc in snap["tool_calls"]:
                res_preview = (tc.get("result") or "（执行中/未完成）")[:240]
                tool_lines.append(f"- `{tc['name']}` -> {res_preview}")
            parts.append("【中断前已执行的工具步骤】\n" + "\n".join(tool_lines))
        if snap["assistant_text"]:
            parts.append(f"【中断前已生成的阶段内容】\n{snap['assistant_text'][:800]}")
        parts.append(f"【用户中断后补充的新要求 / 纠正方向】\n{supplement.strip()}\n\n请基于以上信息继续完成任务。")
        return "\n\n".join(parts)

    def _run_worker(self) -> None:
        for event in self.service.stream_chat(
            user_input=self.user_input,
            session_id=self.session_id,
            config=self.config,
            cancel_event=self.cancel_event,
        ):
            with self._lock:
                if self._status == "cancelled":
                    return
                if event.kind == "tool_call":
                    tc_key = event.tool_call_id or f"tc_{len(self._tool_order)}"
                    self._tool_map[tc_key] = {
                        "name": event.tool_name,
                        "args": event.tool_args,
                        "result": "",
                        "elapsed_ms": 0,
                    }
                    self._tool_order.append(tc_key)
                elif event.kind == "tool_result":
                    tc_key = event.tool_call_id
                    if tc_key in self._tool_map:
                        self._tool_map[tc_key]["result"] = event.content
                        self._tool_map[tc_key]["elapsed_ms"] = event.elapsed_ms
                    else:
                        tc_key = f"tc_{len(self._tool_order)}"
                        self._tool_map[tc_key] = {
                            "name": event.tool_name,
                            "args": {},
                            "result": event.content,
                            "elapsed_ms": event.elapsed_ms,
                        }
                        self._tool_order.append(tc_key)
                elif event.kind == "assistant_message":
                    self._assistant_text = event.content
                elif event.kind == "metrics":
                    self._metrics = event.metrics
                elif event.kind == "cancelled":
                    self._status = "cancelled"
                    return
                elif event.kind == "error":
                    self._error_text = event.content
                    self._status = "error"
                    return

        with self._lock:
            if self._status == "running":
                self._status = "completed"


default_service = CodeGeneratorService()
