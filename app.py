"""Modern Studio Web Workbench for the Code Generator & TDD Verification Agent."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src.agent import default_service
from src.config import DEFAULT_WORKSPACE_DIR, PROVIDER_PRESETS, AgentConfig, detect_provider_preset
from src.llm import test_llm_connection
from src.tools import build_workspace_zip

st.set_page_config(
    page_title="CodeForge AI · 智能代码生成与 TDD 工作台",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #16213e 0%, #0b1020 55%, #070a14 100%);
    color: #e8eefc;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0f1d 100%);
    border-right: 1px solid rgba(99, 132, 255, 0.18);
}
.hero-banner {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.18) 0%, rgba(139, 92, 246, 0.18) 55%, rgba(16, 185, 129, 0.14) 100%);
    border: 1px solid rgba(129, 140, 248, 0.35);
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #c084fc, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}
.hero-subtitle {
    color: #b7c4e0;
    font-size: 0.94rem;
    margin: 0 0 12px 0;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.2);
    border: 1px solid rgba(129, 140, 248, 0.45);
    color: #dbeafe;
}
.pill-green {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(52, 211, 153, 0.45);
    color: #a7f3d0;
}
.metrics-strip {
    margin-top: 8px;
    padding: 8px 12px;
    border-radius: 10px;
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    font-size: 0.8rem;
    color: #94a3b8;
}
div[data-testid="stChatMessage"] {
    background: rgba(17, 24, 39, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EXAMPLE_PROMPTS = [
    ("🧪 TDD 算法实现", "实现一个支持泛型与过期时间(TTL)的 LRU 缓存类，调用 run_pytest_tests 编写边界和过期单元测试并全部跑通，再做 AST 静态检查"),
    ("📦 多文件微型工程", "生成一个微型待办事项命令行工程，保存到 output/todo_app/ 目录（含 models.py、storage.py、test_todo.py、README.md），并运行 pytest 验证"),
    ("📐 科学计算验证", "写一个数值计算第二类曲面积分（向量场通量）的 Python 程序，用球面高斯散度定理构造解析解进行精度验证并输出结果"),
]


def _init_session_state() -> None:
    if "env_config" not in st.session_state:
        st.session_state.env_config = AgentConfig.from_env()
    if "provider_name" not in st.session_state:
        st.session_state.provider_name = detect_provider_preset(st.session_state.env_config.llm_base_url)
    if "base_url_val" not in st.session_state:
        st.session_state.base_url_val = st.session_state.env_config.llm_base_url
    if "model_val" not in st.session_state:
        st.session_state.model_val = st.session_state.env_config.llm_model
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "你好！我是 **CodeForge AI** 代码生成与 TDD 工程助手。\n\n告诉我你想实现的算法、脚本或微型多文件工程，我会自动编写代码、运行 `pytest` 单元测试、执行 AST 静态质量扫描并保存到工作区。",
                "tool_calls": [],
                "metrics": {},
            }
        ]
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = ""


def _on_provider_change() -> None:
    chosen = st.session_state.provider_select
    st.session_state.provider_name = chosen
    preset_url, preset_models = PROVIDER_PRESETS[chosen]
    if preset_url:
        st.session_state.base_url_val = preset_url
    if preset_models:
        st.session_state.model_val = preset_models[0]


def _list_output_files(workspace_dir: Path) -> List[Path]:
    if not workspace_dir.exists():
        return []
    return sorted(p for p in workspace_dir.rglob("*") if p.is_file() and p.name != ".gitkeep")


def _render_tool_calls(tool_calls: List[Dict[str, Any]]) -> None:
    icon_map = {
        "run_pytest_tests": "🧪",
        "execute_python_code": "▶️",
        "check_code_quality": "🔎",
        "save_code_to_file": "💾",
        "read_file": "📖",
        "list_workspace_files": "📁",
    }
    for tc in tool_calls:
        icon = icon_map.get(tc["name"], "🛠️")
        elapsed = tc.get("elapsed_ms", 0)
        suffix = f" · {elapsed} ms" if elapsed else ""
        with st.expander(f"{icon} 工具调用：`{tc['name']}`{suffix}"):
            st.markdown("**输入参数**")
            st.json(tc.get("args", {}))
            if tc.get("result"):
                st.markdown("**执行输出**")
                st.code(tc["result"], language="text")


def _render_metrics(metrics: Dict[str, Any]) -> None:
    if not metrics:
        return
    steps = metrics.get("llm_steps", 0)
    tools_n = metrics.get("tool_calls_count", 0)
    turn_ms = metrics.get("total_turn_ms", 0)
    tool_ms = metrics.get("total_tool_ms", 0)
    tokens = metrics.get("total_tokens", 0)
    token_part = f" · 🪙 {tokens} tokens" if tokens else ""
    st.markdown(
        f"<div class='metrics-strip'>⚡ ReAct 推理 {steps} 步 · 🛠️ 工具调用 {tools_n} 次（{tool_ms} ms）"
        f" · ⏱️ 总耗时 {turn_ms / 1000:.2f}s{token_part}</div>",
        unsafe_allow_html=True,
    )


_init_session_state()
env_cfg: AgentConfig = st.session_state.env_config

# -------------------------- 侧边栏：多厂商 API 中心 + 会话 + 工作区文件树 --------------------------
with st.sidebar:
    st.markdown("### 🔌 多厂商模型中心")
    provider_list = list(PROVIDER_PRESETS.keys())
    default_idx = provider_list.index(st.session_state.provider_name) if st.session_state.provider_name in provider_list else 0
    st.selectbox(
        "选择模型厂商（一键填充地址与模型）",
        options=provider_list,
        index=default_idx,
        key="provider_select",
        on_change=_on_provider_change,
    )

    api_key = st.text_input("LLM API Key", value=env_cfg.llm_api_key, type="password", placeholder="sk-...")
    base_url = st.text_input("LLM Base URL", key="base_url_val")

    _, recommended_models = PROVIDER_PRESETS[st.session_state.provider_name]
    if recommended_models:
        quick_model = st.selectbox(
            "推荐模型快捷选择",
            options=recommended_models + ["自定义输入"],
            index=recommended_models.index(st.session_state.model_val)
            if st.session_state.model_val in recommended_models
            else len(recommended_models),
        )
        if quick_model != "自定义输入":
            st.session_state.model_val = quick_model

    model_name = st.text_input("当前模型名称", key="model_val")

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        temperature = st.slider("Temperature", 0.0, 1.0, float(env_cfg.temperature), 0.05)
    with col_t2:
        code_timeout = st.number_input("沙箱超时(秒)", min_value=1, max_value=60, value=int(env_cfg.code_timeout))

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

    if st.button("🩺 测试 API 连通性", use_container_width=True):
        with st.spinner("正在测试接口连通性..."):
            ok, msg = test_llm_connection(runtime_config)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.divider()
    st.markdown("### 💬 会话控制")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("🔄 新建对话", use_container_width=True):
            default_service.memory.clear(st.session_state.session_id)
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "已开启新会话，请描述你需要实现的代码或工程需求。",
                    "tool_calls": [],
                    "metrics": {},
                }
            ]
            st.rerun()
    with col_s2:
        md_export = default_service.memory.export_markdown(st.session_state.session_id)
        st.download_button(
            "📥 导出对话",
            data=md_export,
            file_name=f"codeforge_{st.session_state.session_id[:8]}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.divider()
    st.markdown("### 📦 工作区产物 (`output/`)")
    saved_files = _list_output_files(runtime_config.workspace_dir)
    if not saved_files:
        st.caption("暂无已保存文件，可让 Agent 生成并保存多文件工程。")
    else:
        st.caption(f"共 {len(saved_files)} 个文件")
        rel_names = [p.relative_to(runtime_config.workspace_dir).as_posix() for p in saved_files]
        selected_rel = st.selectbox("选择文件预览", rel_names, label_visibility="collapsed")
        selected_path = runtime_config.workspace_dir / selected_rel
        try:
            file_content = selected_path.read_text(encoding="utf-8")
            with st.expander(f"预览 `{selected_rel}`", expanded=False):
                lang = "markdown" if selected_path.suffix == ".md" else "python"
                st.code(file_content, language=lang, line_numbers=True)
        except Exception as exc:
            st.warning(f"无法预览：{exc}")

        zip_bytes = build_workspace_zip(runtime_config.workspace_dir)
        st.download_button(
            "🗜️ 一键打包下载工作区 (.zip)",
            data=zip_bytes,
            file_name="codeforge_workspace.zip",
            mime="application/zip",
            use_container_width=True,
        )

# -------------------------- 主页面 Hero Banner --------------------------
active_provider = st.session_state.provider_name
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">⚡ CodeForge AI · 智能代码生成与 TDD 工程工作台</div>
        <div class="hero-subtitle">LangGraph ReAct 引擎驱动 · 自动化 pytest 单元测试闭环 · AST 静态质量扫描 · 多文件工程沙箱</div>
        <div class="pill-row">
            <span class="pill">🔌 厂商：{active_provider}</span>
            <span class="pill">🤖 模型：{runtime_config.llm_model or '未设置'}</span>
            <span class="pill pill-green">🛠️ 6 大内置工程工具</span>
            <span class="pill pill-green">🧪 TDD 自愈验证</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("**🚀 高阶场景一键体验**")
ex_cols = st.columns(len(EXAMPLE_PROMPTS))
for idx, (label, prompt_text) in enumerate(EXAMPLE_PROMPTS):
    with ex_cols[idx]:
        if st.button(label, key=f"example_{idx}", use_container_width=True, help=prompt_text):
            st.session_state.pending_prompt = prompt_text
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("tool_calls"):
            _render_tool_calls(msg["tool_calls"])
        st.markdown(msg["content"])
        if msg.get("metrics"):
            _render_metrics(msg["metrics"])

chat_input_val = st.chat_input("描述你想实现的算法、数值计算脚本或微型多文件工程...")
user_input = chat_input_val or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = ""

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input, "tool_calls": [], "metrics": {}})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        tool_container = st.container()
        message_placeholder = st.empty()
        full_response = ""
        recorded_tools: Dict[str, Dict[str, Any]] = {}
        tool_order: List[str] = []
        turn_metrics: Dict[str, Any] = {}

        with st.spinner("⚡ CodeForge AI 正在推理、编写代码并运行沙箱验证..."):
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

                elif event.kind == "metrics":
                    turn_metrics = event.metrics

                elif event.kind == "error":
                    full_response = f"❌ {event.content}"
                    message_placeholder.error(event.content)

        if not full_response:
            full_response = "任务已执行完成。"
            message_placeholder.markdown(full_response)
        if turn_metrics:
            _render_metrics(turn_metrics)

    ordered_tool_records = [recorded_tools[k] for k in tool_order]
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "tool_calls": ordered_tool_records,
            "metrics": turn_metrics,
        }
    )
    st.rerun()
