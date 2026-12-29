"""Modern Studio Web Workbench for CodeForge AI: Rollback/Retry, Interrupt & Supplement, Wide Preview."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from src.agent import AgentTaskRunner, default_service
from src.config import DEFAULT_WORKSPACE_DIR, PROVIDER_PRESETS, AgentConfig, detect_provider_preset
from src.llm import test_llm_connection
from src.tools import analyze_code_quality, build_workspace_zip, run_python_code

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
    padding: 18px 24px;
    margin-bottom: 16px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.7rem;
    font-weight: 800;
    background: linear-gradient(90deg, #60a5fa, #c084fc, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}
.hero-subtitle { color: #b7c4e0; font-size: 0.94rem; margin: 0 0 10px 0; }
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600;
    background: rgba(99, 102, 241, 0.22); border: 1px solid rgba(129, 140, 248, 0.45); color: #dbeafe;
}
.pill-green { background: rgba(16, 185, 129, 0.2); border-color: rgba(52, 211, 153, 0.45); color: #a7f3d0; }
.pill-amber { background: rgba(245, 158, 11, 0.2); border-color: rgba(251, 191, 36, 0.45); color: #fde68a; }
.metrics-strip {
    margin-top: 8px; padding: 8px 12px; border-radius: 10px;
    background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(148, 163, 184, 0.22);
    font-size: 0.82rem; color: #94a3b8;
}
.interrupt-banner {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(251, 191, 36, 0.48);
    border-radius: 14px;
    padding: 14px 18px;
    margin: 10px 0;
}
.live-banner {
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(96, 165, 250, 0.45);
    border-radius: 14px;
    padding: 14px 18px;
    margin: 10px 0;
}
div[data-testid="stChatMessage"] {
    background: rgba(17, 24, 39, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
/* Larger, clearer code rendering everywhere */
pre, code {
    font-size: 0.94rem !important;
    line-height: 1.58 !important;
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
                "content": "你好！我是 **CodeForge AI** 代码生成与 TDD 工程助手。\n\n支持 **运行中随时中断补充信息**、**任意轮次一键回滚/重试**（任务失败无需复制粘贴）以及 **大屏工作区代码预览与直接运行**。",
                "tool_calls": [],
                "metrics": {},
                "failed": False,
            }
        ]
    if "active_runner" not in st.session_state:
        st.session_state.active_runner = None
    if "interrupted_snapshot" not in st.session_state:
        st.session_state.interrupted_snapshot = None
    if "interrupted_runner" not in st.session_state:
        st.session_state.interrupted_runner = None
    if "draft_prompt" not in st.session_state:
        st.session_state.draft_prompt = ""
    if "preview_file_rel" not in st.session_state:
        st.session_state.preview_file_rel = ""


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
    return sorted(
        p for p in workspace_dir.rglob("*")
        if p.is_file()
        and p.name != ".gitkeep"
        and "__pycache__" not in p.parts
        and p.suffix.lower() not in {".pyc", ".pyo"}
    )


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
        status = "✅" if tc.get("result") else "⏳"
        suffix = f" · {elapsed} ms" if elapsed else ""
        with st.expander(f"{status} {icon} 工具调用：`{tc['name']}`{suffix}"):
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


def _start_agent_turn(prompt_text: str, runtime_config: AgentConfig) -> None:
    """Append user prompt to UI transcript and launch an interruptible background AgentTaskRunner."""
    st.session_state.interrupted_snapshot = None
    st.session_state.interrupted_runner = None
    st.session_state.draft_prompt = ""
    st.session_state.messages.append(
        {"role": "user", "content": prompt_text, "tool_calls": [], "metrics": {}, "failed": False}
    )
    runner = AgentTaskRunner(
        service=default_service,
        user_input=prompt_text,
        session_id=st.session_state.session_id,
        config=runtime_config,
    ).start()
    st.session_state.active_runner = runner


def _rollback_ui_and_memory(user_msg_idx: int) -> str:
    """Roll back both UI messages and SessionMemoryStore to right before `user_msg_idx`."""
    # Count which 0-indexed user turn this is
    user_turn_idx = sum(1 for i in range(user_msg_idx) if st.session_state.messages[i]["role"] == "user")
    prompt_text = st.session_state.messages[user_msg_idx]["content"]
    # Truncate UI history to strictly before this user message
    st.session_state.messages = st.session_state.messages[:user_msg_idx]
    # Sync memory store (safe even if last turn failed and wasn't stored in memory)
    default_service.memory.rollback_to_turn(st.session_state.session_id, user_turn_idx)
    return prompt_text


@st.dialog("🖥️ 全屏代码大屏预览", width="large")
def _open_fullscreen_file_dialog(file_path: Path, rel_name: str, workspace_dir: Path, timeout: int) -> None:
    content = file_path.read_text(encoding="utf-8", errors="replace")
    lines_cnt = len(content.splitlines())
    st.caption(f"路径：`output/{rel_name}` · {lines_cnt} 行 · {file_path.stat().st_size} bytes")
    lang = "markdown" if file_path.suffix == ".md" else ("json" if file_path.suffix == ".json" else "python")
    st.code(content, language=lang, line_numbers=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if file_path.suffix == ".py" and st.button("▶️ 运行此文件", key="dlg_run", use_container_width=True):
            st.code(run_python_code(content, workspace_dir=workspace_dir, timeout=timeout), language="text")
    with c2:
        if file_path.suffix == ".py" and st.button("🔎 AST 静态检查", key="dlg_ast", use_container_width=True):
            st.info(analyze_code_quality(content))
    with c3:
        st.download_button(
            f"⬇️ 下载 {file_path.name}",
            data=content,
            file_name=file_path.name,
            use_container_width=True,
        )


_init_session_state()
env_cfg: AgentConfig = st.session_state.env_config

# -------------------------- 侧边栏：多厂商 API 中心 + 会话 + 快捷文件入口 --------------------------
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
    st.markdown("### 💬 会话与回滚")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("🔄 新建对话", use_container_width=True):
            if st.session_state.active_runner is not None:
                st.session_state.active_runner.request_cancel()
            st.session_state.active_runner = None
            st.session_state.interrupted_snapshot = None
            st.session_state.interrupted_runner = None
            st.session_state.draft_prompt = ""
            default_service.memory.clear(st.session_state.session_id)
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "已开启新会话，请描述你需要实现的代码或工程需求。",
                    "tool_calls": [],
                    "metrics": {},
                    "failed": False,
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
        st.caption("暂无已保存文件")
    else:
        rel_names = [p.relative_to(runtime_config.workspace_dir).as_posix() for p in saved_files]
        selected_side = st.selectbox("快速选择文件", rel_names, label_visibility="collapsed")
        if st.button("🖥️ 弹窗全屏查看此文件", use_container_width=True):
            _open_fullscreen_file_dialog(
                runtime_config.workspace_dir / selected_side,
                selected_side,
                runtime_config.workspace_dir,
                runtime_config.code_timeout,
            )
        zip_bytes = build_workspace_zip(runtime_config.workspace_dir)
        st.download_button(
            "🗜️ 一键打包下载 (.zip)",
            data=zip_bytes,
            file_name="codeforge_workspace.zip",
            mime="application/zip",
            use_container_width=True,
        )

# -------------------------- 主页面 Hero Banner --------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">⚡ CodeForge AI · 智能代码生成与 TDD 工程工作台</div>
        <div class="hero-subtitle">支持运行中随时中断补充信息 · 失败/任意轮次一键回滚重试 · 大屏代码预览与沙箱直跑</div>
        <div class="pill-row">
            <span class="pill">🔌 厂商：{st.session_state.provider_name}</span>
            <span class="pill">🤖 模型：{runtime_config.llm_model or '未设置'}</span>
            <span class="pill pill-green">🧪 TDD 自动测试</span>
            <span class="pill pill-amber">⏹️ 可中断补充 / ⏪ 一键回滚</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------- 主区域大屏双标签工作台 --------------------------
main_tab_chat, main_tab_preview = st.tabs([
    "💬 智能对话 · 中断补充 · 回滚重试",
    f"🖥️ 工作区大屏代码预览与编辑 ({len(saved_files)})",
])

with main_tab_chat:
    # 快捷场景
    ex_cols = st.columns(len(EXAMPLE_PROMPTS))
    for idx, (label, prompt_text) in enumerate(EXAMPLE_PROMPTS):
        with ex_cols[idx]:
            if st.button(
                label,
                key=f"example_{idx}",
                use_container_width=True,
                help=prompt_text,
                disabled=st.session_state.active_runner is not None,
            ):
                _start_agent_turn(prompt_text, runtime_config)
                st.rerun()

    # 渲染历史对话（每条用户消息自带一键重试 + 回滚编辑，省去复制粘贴！）
    is_busy = st.session_state.active_runner is not None
    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
                if not is_busy:
                    act_c1, act_c2, _ = st.columns([1.1, 1.4, 5.5])
                    with act_c1:
                        if st.button("🔄 重试本轮", key=f"retry_turn_{idx}", use_container_width=True):
                            prompt_to_retry = _rollback_ui_and_memory(idx)
                            _start_agent_turn(prompt_to_retry, runtime_config)
                            st.rerun()
                    with act_c2:
                        if st.button("⏪ 回滚并编辑", key=f"edit_turn_{idx}", use_container_width=True):
                            rolled_prompt = _rollback_ui_and_memory(idx)
                            st.session_state.draft_prompt = rolled_prompt
                            st.rerun()
            else:
                if msg.get("tool_calls"):
                    _render_tool_calls(msg["tool_calls"])
                if msg.get("failed"):
                    st.error(msg["content"])
                else:
                    st.markdown(msg["content"])
                if msg.get("metrics"):
                    _render_metrics(msg["metrics"])

    # 实时运行面板（使用 @st.fragment 局部轮询，随时点击中断！）
    if st.session_state.active_runner is not None:

        @st.fragment(run_every=0.5)
        def _live_execution_panel() -> None:
            runner: AgentTaskRunner | None = st.session_state.active_runner
            if runner is None:
                return
            snap = runner.snapshot()
            status = snap["status"]

            if status == "running":
                st.markdown(
                    f"""
                    <div class="live-banner">
                        <b>⚡ Agent 正在执行中</b>（已运行 {snap['elapsed_ms'] / 1000:.1f}s · 已触发 {len(snap['tool_calls'])} 次工具调用）
                        <div style="font-size:0.84rem;color:#cbd5e1;margin-top:4px;">如果发现方向偏差或想补充约束条件，可随时点击下方按钮立即中断。</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("⏹️ 立即中断并补充信息", type="primary", use_container_width=True):
                    runner.request_cancel()
                    st.session_state.interrupted_snapshot = runner.snapshot()
                    st.session_state.interrupted_runner = runner
                    st.session_state.active_runner = None
                    # Roll back the unfinished user message from messages list so user can resume cleanly
                    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                        st.session_state.messages.pop()
                    st.rerun(scope="app")

                if snap["tool_calls"]:
                    _render_tool_calls(snap["tool_calls"])
                if snap["assistant_text"]:
                    with st.chat_message("assistant"):
                        st.markdown(snap["assistant_text"])
                return

            # Worker finished (completed / error / cancelled) -> commit to session_state and refresh whole app
            st.session_state.active_runner = None
            if status == "completed":
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": snap["assistant_text"] or "任务已执行完成。",
                        "tool_calls": snap["tool_calls"],
                        "metrics": snap["metrics"],
                        "failed": False,
                    }
                )
            elif status == "error":
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": snap["error_text"] or "执行出现未知错误。",
                        "tool_calls": snap["tool_calls"],
                        "metrics": snap["metrics"],
                        "failed": True,
                    }
                )
            elif status == "cancelled":
                st.session_state.interrupted_snapshot = snap
                st.session_state.interrupted_runner = runner
                if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
                    st.session_state.messages.pop()
            st.rerun(scope="app")

        _live_execution_panel()

    # 中断后的「补充信息并继续」交互面板
    if st.session_state.interrupted_snapshot is not None and st.session_state.active_runner is None:
        isnap = st.session_state.interrupted_snapshot
        irunner: AgentTaskRunner | None = st.session_state.interrupted_runner
        st.markdown(
            """
            <div class="interrupt-banner">
                <b>⏸️ 任务已中断 · 等待你补充信息或调整指令</b>
                <div style="font-size:0.86rem;color:#fef3c7;margin-top:4px;">已为你保留原指令与中断前完成的工具调用结果，无需重新复制。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"原指令：{isnap['user_input']}")
        if isnap["tool_calls"]:
            _render_tool_calls(isnap["tool_calls"])

        supplement_input = st.text_area(
            "补充信息 / 纠正方向（例如：改用数值积分库、增加异常校验、修改输出格式）",
            height=90,
            key="supplement_box",
        )
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            if st.button("▶️ 带着补充信息继续执行", type="primary", use_container_width=True):
                if not supplement_input.strip():
                    st.warning("请先输入要补充的信息，或点击「直接重试原指令」。")
                else:
                    combined = (
                        irunner.build_supplement_prompt(supplement_input)
                        if irunner is not None
                        else f"{isnap['user_input']}\n\n补充要求：{supplement_input.strip()}"
                    )
                    _start_agent_turn(combined, runtime_config)
                    st.rerun()
        with sc2:
            if st.button("🔄 直接重试原指令", use_container_width=True):
                _start_agent_turn(isnap["user_input"], runtime_config)
                st.rerun()
        with sc3:
            if st.button("⏪ 回滚到编辑框", use_container_width=True):
                st.session_state.draft_prompt = isnap["user_input"]
                st.session_state.interrupted_snapshot = None
                st.session_state.interrupted_runner = None
                st.rerun()

    # 回滚后的「免复制编辑重发区」
    if st.session_state.draft_prompt and st.session_state.active_runner is None:
        st.info("⏪ 已回滚该轮指令并自动填回下方，可直接微调后重发（无需复制粘贴）：")
        edited_prompt = st.text_area("编辑回滚指令", value=st.session_state.draft_prompt, height=100, key="edit_draft_area")
        ec1, ec2 = st.columns([2, 1])
        with ec1:
            if st.button("🚀 发送修改后的指令", type="primary", use_container_width=True):
                if edited_prompt.strip():
                    _start_agent_turn(edited_prompt.strip(), runtime_config)
                    st.rerun()
        with ec2:
            if st.button("✖️ 取消编辑", use_container_width=True):
                st.session_state.draft_prompt = ""
                st.rerun()

    # 标准底部输入框
    chat_input_val = st.chat_input(
        "描述你想实现的算法、数值计算脚本或微型多文件工程...",
        disabled=st.session_state.active_runner is not None,
    )
    if chat_input_val:
        _start_agent_turn(chat_input_val.strip(), runtime_config)
        st.rerun()

# -------------------------- Tab 2：大屏全宽工作区代码预览与在线编辑运行 --------------------------
with main_tab_preview:
    saved_files = _list_output_files(runtime_config.workspace_dir)
    if not saved_files:
        st.info("工作区 `output/` 暂无已保存文件。你可以在对话中要求 Agent 将代码或微型工程保存到本地后，在此大屏预览、编辑并一键运行。")
    else:
        rel_names = [p.relative_to(runtime_config.workspace_dir).as_posix() for p in saved_files]
        col_sel, col_mode, col_dl = st.columns([3, 1.5, 1.5])
        with col_sel:
            selected_rel = st.selectbox("选择要大屏预览的工作区文件", rel_names)
        with col_mode:
            edit_mode = st.toggle("✏️ 开启在线编辑", value=False)
        with col_dl:
            zip_bytes = build_workspace_zip(runtime_config.workspace_dir)
            st.download_button(
                "🗜️ 打包下载全部 (.zip)",
                data=zip_bytes,
                file_name="codeforge_workspace.zip",
                mime="application/zip",
                use_container_width=True,
            )

        target_path = runtime_config.workspace_dir / selected_rel
        file_text = target_path.read_text(encoding="utf-8", errors="replace")
        line_cnt = len(file_text.splitlines())

        st.caption(f"📄 当前文件：`output/{selected_rel}` · 共 **{line_cnt}** 行 · **{target_path.stat().st_size}** bytes")

        if edit_mode:
            new_text = st.text_area("大屏代码编辑器", value=file_text, height=520, key=f"editor_{selected_rel}")
            if st.button("💾 保存修改到文件", type="primary"):
                target_path.write_text(new_text, encoding="utf-8")
                st.success(f"已保存修改至 `output/{selected_rel}`！")
                st.rerun()
            display_text = new_text
        else:
            lang = "markdown" if target_path.suffix == ".md" else ("json" if target_path.suffix == ".json" else "python")
            st.code(file_text, language=lang, line_numbers=True)
            display_text = file_text

        a1, a2, a3 = st.columns(3)
        with a1:
            if target_path.suffix == ".py" and st.button("▶️ 在沙箱运行此文件", type="primary", use_container_width=True):
                with st.spinner("沙箱运行中..."):
                    out = run_python_code(display_text, workspace_dir=runtime_config.workspace_dir, timeout=runtime_config.code_timeout)
                st.code(out, language="text")
        with a2:
            if target_path.suffix == ".py" and st.button("🔎 执行 AST 静态检查", use_container_width=True):
                st.info(analyze_code_quality(display_text))
        with a3:
            st.download_button(
                f"⬇️ 下载 {target_path.name}",
                data=display_text,
                file_name=target_path.name,
                use_container_width=True,
            )
