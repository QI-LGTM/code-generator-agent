"""Unit tests for config, rollback memory, cooperative cancellation, and background AgentTaskRunner."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent import AgentTaskRunner, CodeGeneratorService, SessionMemoryStore, trim_history_by_turns
from src.config import AgentConfig


class _FakeToolCallingChatModel(BaseChatModel):
    """Deterministic mock chat model that invokes a tool on turn 1 and replies on turn 2."""

    delay_seconds: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "fake-tool-calling"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_FakeToolCallingChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        has_tool_result = any(isinstance(m, ToolMessage) for m in messages)
        if not has_tool_result:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute_python_code",
                        "args": {"code": "print(6 * 7)"},
                        "id": "call_mock_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            ai_msg = AIMessage(content="代码已执行验证，计算结果为 42。")
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def test_config_validation():
    assert AgentConfig(llm_api_key="").validate() is not None
    assert AgentConfig(llm_api_key="your_api_key_here").validate() is not None
    assert AgentConfig(llm_api_key="sk-test-123456").validate() is None


def test_trim_history_by_turns_keeps_complete_turns():
    messages: List[BaseMessage] = [
        HumanMessage(content="turn 1"),
        AIMessage(content="reply 1"),
        HumanMessage(content="turn 2"),
        AIMessage(content="reply 2"),
        HumanMessage(content="turn 3"),
        AIMessage(content="reply 3"),
    ]
    trimmed = trim_history_by_turns(messages, max_turns=2)
    assert len(trimmed) == 4
    assert trimmed[0].content == "turn 2"
    assert trimmed[-1].content == "reply 3"


def test_session_memory_rollback_and_export():
    store = SessionMemoryStore(max_turns=5)
    store.append_turn("s1", "q1", "a1")
    store.append_turn("s1", "q2", "a2")
    store.append_turn("s1", "q3", "a3")

    assert store.turn_count("s1") == 3
    rolled = store.rollback_to_turn("s1", 1)
    assert rolled == "q2"
    assert store.turn_count("s1") == 1
    assert store.get_messages("s1")[0].content == "q1"

    popped = store.pop_last_turn("s1")
    assert popped == "q1"
    assert store.turn_count("s1") == 0


def test_stream_chat_executes_tool_and_records_history(tmp_path: Path):
    service = CodeGeneratorService(llm_override=_FakeToolCallingChatModel())
    cfg = AgentConfig(llm_api_key="sk-mock", workspace_dir=tmp_path, code_timeout=5)

    events = list(service.stream_chat("计算 6 * 7 并运行验证", session_id="test-session", config=cfg))
    kinds = [e.kind for e in events]

    assert "tool_call" in kinds
    assert "tool_result" in kinds
    assert "assistant_message" in kinds
    assert "metrics" in kinds

    tool_results = [e for e in events if e.kind == "tool_result"]
    assert "42" in tool_results[0].content


def test_stream_chat_cooperative_cancellation_and_runner_supplement(tmp_path: Path):
    service = CodeGeneratorService(llm_override=_FakeToolCallingChatModel(delay_seconds=0.15))
    cfg = AgentConfig(llm_api_key="sk-mock", workspace_dir=tmp_path, code_timeout=5)

    # Pre-cancelled event stops immediately without polluting memory
    cancel_evt = threading.Event()
    cancel_evt.set()
    cancelled_events = list(
        service.stream_chat("写一个排序", session_id="cancel-s", config=cfg, cancel_event=cancel_evt)
    )
    assert any(e.kind == "cancelled" for e in cancelled_events)
    assert service.memory.turn_count("cancel-s") == 0

    # Background runner cancellation + supplement prompt composition
    runner = AgentTaskRunner(service=service, user_input="写一个曲面积分程序", session_id="run-s", config=cfg).start()
    time.sleep(0.05)
    runner.request_cancel()
    runner.join(timeout=3)
    snap = runner.snapshot()
    assert snap["status"] == "cancelled"

    sup_prompt = runner.build_supplement_prompt("请改用球坐标参数化计算")
    assert "写一个曲面积分程序" in sup_prompt
    assert "请改用球坐标参数化计算" in sup_prompt
