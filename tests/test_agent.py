"""Unit tests for configuration validation, turn-safe memory, and ReAct streaming service."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.agent import CodeGeneratorService, SessionMemoryStore, trim_history_by_turns
from src.config import AgentConfig


class _FakeToolCallingChatModel(BaseChatModel):
    """Deterministic mock chat model that invokes a tool on turn 1 and replies on turn 2."""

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
    empty_cfg = AgentConfig(llm_api_key="")
    assert empty_cfg.validate() is not None

    placeholder_cfg = AgentConfig(llm_api_key="your_api_key_here")
    assert placeholder_cfg.validate() is not None

    valid_cfg = AgentConfig(llm_api_key="sk-test-123456")
    assert valid_cfg.validate() is None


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


def test_session_memory_isolation_and_export():
    store = SessionMemoryStore(max_turns=2)
    store.append_turn("s1", "q1", "a1")
    store.append_turn("s1", "q2", "a2")
    store.append_turn("s1", "q3", "a3")
    store.append_turn("s2", "other", "reply")

    s1_msgs = store.get_messages("s1")
    assert len(s1_msgs) == 4
    assert s1_msgs[0].content == "q2"

    assert len(store.get_messages("s2")) == 2
    md = store.export_markdown("s1")
    assert "q2" in md and "a3" in md


def test_stream_chat_executes_tool_and_records_history(tmp_path: Path):
    service = CodeGeneratorService(llm_override=_FakeToolCallingChatModel())
    cfg = AgentConfig(llm_api_key="sk-mock", workspace_dir=tmp_path, code_timeout=5)

    events = list(service.stream_chat("计算 6 * 7 并运行验证", session_id="test-session", config=cfg))
    kinds = [e.kind for e in events]

    assert "tool_call" in kinds
    assert "tool_result" in kinds
    assert "assistant_message" in kinds

    tool_results = [e for e in events if e.kind == "tool_result"]
    assert "42" in tool_results[0].content

    history = service.memory.get_messages("test-session")
    assert len(history) == 2
    assert "42" in history[1].content
