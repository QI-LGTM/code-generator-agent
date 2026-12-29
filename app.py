"""Streamlit Web Workbench for the Code Generator Agent."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src.agent import default_service
from src.config import DEFAULT_WORKSPACE_DIR, AgentConfig

st.set_page_config(
    page_title="代码生成 Agent 工作台",
    page_icon="💻",
    layout="wide",
)

EXAMPLE_PROMPTS = [
    "写一个带类型注解的归并排序函数，并用多组边界用例执行验证",
    "编写一个统计文本词频的 Python 脚本，执行测试后保存到 word_freq.py",
    "写一个带重试和超时处理的指数退避装饰器，做静态质量检查并运行自测",
]


def _init_session_state() -> None:
    if "env_config" not in st.session_state:
        st.session_state.env_config = AgentConfig.from_env()
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "你好！我是 Python 代码生成与验证助手。请描述你需要实现的功能，我可以自动编写代码、运行测试、做静态质量检查并将代码保存到工作区。",
                "tool_calls": [],
            }
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = ""


def _list_output_files(workspace_dir: Path) -> List[Path]:
    if not workspace_dir.exists():
        return []
    return sorted(
        p for p in workspace_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep"
    )


def _render_tool_calls(tool_calls: List[Dict[str, Any]]) -> None:
    for tc in tool_calls:
        elapsed = tc.get("elapsed_ms", 0)
        suffix = f"（{elapsed} ms）" if elapsed else ""
        with st.expander(f"🛠️ 工具调用：`{tc['name']}`{suffix}"):
            st.markdown("**调用参数**")
            st.json(tc.get("args", {}))
            if tc.get("result"):
                st.markdown("**执行结果**")
                st.code(tc["result"], language="text")


_init_session_state()
env_cfg: AgentConfig = st.session_state.env_config

# -------------------------- 侧边栏：配置 + 会话 + 工作区文件 --------------------------
with st.sidebar:
    st.header("⚙️ 运行配置")
    api_key = st.text_input("LLM API Key", value=env_cfg.llm_api_key, type="password")
    base_url = st.text_input("LLM Base URL", value=env_cfg.llm_base_url)
    model_name = st.text_input("模型名称", value=env_cfg.llm_model)

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        temperature = st.slider("Temperature", 0.0, 1.0, float(env_cfg.temperature), 0.05)
    with col_t2:
        code_timeout = st.number_input("执行超时(秒)", min_value=1, max_value=60, value=int(env_cfg.code_timeout))

    max_turns = st.slider("记忆保留轮数", 2, 30, int(env_cfg.max_history_turns), 1)

    runtime_config = AgentConfig(
        llm_api_key=api_key.strip(),
        llm_base_url=base_url.strip(),
        llm_model=model_name.strip(),
        temperature=temperature,
        max_retry=env_cfg.max_retry,
        request_timeout=env_cfg.request_timeout,
        code_timeout=int(code_timeout),
        max_history_turns=int(max_turns),
        max_output_chars=env_cfg.max_output_chars,
        workspace_dir=DEFAULT_WORKSPACE_DIR,
    )

    st.divider()
    st.subheader("💬 会话管理")
    st.caption(f"当前会话 ID：`{st.session_state.session_id[:8]}`")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("🔄 新建对话", use_container_width=True):
            default_service.memory.clear(st.session_state.session_id)
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "已开启新对话，请描述你需要实现的代码功能。",
                    "tool_calls": [],
                }
            ]
            st.rerun()
    with col_s2:
        md_export = default_service.memory.export_markdown(st.session_state.session_id)
        st.download_button(
            "📥 导出记录",
            data=md_export,
            file_name=f"chat_{st.session_state.session_id[:8]}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.subheader("📁 工作区文件 (`output/`)")
    saved_files = _list_output_files(runtime_config.workspace_dir)
    if not saved_files:
        st.caption("暂无已保存文件")
    else:
        rel_names = [p.relative_to(runtime_config.workspace_dir).as_posix() for p in saved_files]
        selected_rel = st.selectbox("选择文件预览", rel_names, label_visibility="collapsed")
        selected_path = runtime_config.workspace_dir / selected_rel
        try:
            file_content = selected_path.read_text(encoding="utf-8")
            with st.expander(f"预览 `{selected_rel}`", expanded=False):
                st.code(file_content, language="python", line_numbers=True)
            st.download_button(
                f"⬇️ 下载 {selected_path.name}",
                data=file_content,
                file_name=selected_path.name,
                mime="text/x-python",
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(f"无法预览文件：{exc}")

# -------------------------- 主页面 --------------------------
st.title("💻 智能代码生成与验证 Agent")
st.caption("基于 LangGraph ReAct 架构 | AST 静态质量检查 · 沙箱执行验证 · 工作区安全文件管理")

with st.expander("💡 快速示例（点击直接发起）", expanded=False):
    cols = st.columns(len(EXAMPLE_PROMPTS))
    for idx, prompt_text in enumerate(EXAMPLE_PROMPTS):
        with cols[idx]:
            if st.button(prompt_text, key=f"example_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt_text
                st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("tool_calls"):
            _render_tool_calls(msg["tool_calls"])
        st.markdown(msg["content"])

chat_input_val = st.chat_input("请输入代码需求，例如：写一个快排算法并执行边界测试")
user_input = chat_input_val or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = ""

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input, "tool_calls": []})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        tool_container = st.container()
        message_placeholder = st.empty()
        full_response = ""
        recorded_tools: Dict[str, Dict[str, Any]] = {}
        tool_order: List[str] = []

        with st.spinner("Agent 正在思考并调用工具..."):
            for event in default_service.stream_chat(
                user_input=user_input,
                session_id=st.session_state.session_id,
                config=runtime_config,
            ):
                if event.kind == "tool_call":
                    tc_key = event.tool_call_id or f"tc_{len(tool_order)}"
                    recorded_tools[tc_key] = {
                        "name": event.tool_name,
                        "args": event.tool_args,
                        "result": "",
                        "elapsed_ms": 0,
                    }
                    tool_order.append(tc_key)

                elif event.kind == "tool_result":
                    tc_key = event.tool_call_id
                    if tc_key in recorded_tools:
                        recorded_tools[tc_key]["result"] = event.content
                        recorded_tools[tc_key]["elapsed_ms"] = event.elapsed_ms
                        tc_item = recorded_tools[tc_key]
                    else:
                        tc_key = f"tc_{len(tool_order)}"
                        tc_item = {
                            "name": event.tool_name,
                            "args": {},
                            "result": event.content,
                            "elapsed_ms": event.elapsed_ms,
                        }
                        recorded_tools[tc_key] = tc_item
                        tool_order.append(tc_key)

                    with tool_container:
                        _render_tool_calls([tc_item])

                elif event.kind == "assistant_message":
                    full_response = event.content
                    message_placeholder.markdown(full_response)

                elif event.kind == "error":
                    full_response = f"❌ {event.content}"
                    message_placeholder.error(event.content)

        if not full_response:
            full_response = "任务已执行完成。"
            message_placeholder.markdown(full_response)

    ordered_tool_records = [recorded_tools[k] for k in tool_order]
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "tool_calls": ordered_tool_records,
        }
    )
    st.rerun()
