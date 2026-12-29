# CodeForge AI 技术设计文档

## 1. 整体架构

```mermaid
flowchart TD
    UI["Studio 交互层 (app.py): 暗色工作台 / 多厂商切换 / 文件预览与ZIP导出 / 遥测条"]
    Service["核心编排层 (src/agent.py): CodeGeneratorService / SessionMemoryStore / TurnMetrics"]
    Graph["LangGraph ReAct 引擎 (stream_mode=updates)"]
    LLM["多厂商适配层 (src/llm.py, src/config.py): PROVIDER_PRESETS + 安全 HTTP 头"]
    Tools["沙箱工具层 (src/tools.py): 6 大工程工具"]

    UI --> Service
    Service --> Graph
    Graph --> LLM
    Graph --> Tools
```

## 2. 关键工程能力设计

1. **多厂商兼容与网络稳定性 (`src/config.py`, `src/llm.py`)**：通过 `PROVIDER_PRESETS` 封装主流厂商 Base URL 与推荐模型列表；显式配置 `default_headers={"Accept-Encoding": "gzip, deflate"}`，避免部分 Python 发行版中 `httpx` 与 `brotli`/`zstd` 解压参数不兼容导致的运行时异常。
2. **TDD 隔离测试沙箱 (`run_pytest_tests`)**：将源码与测试代码写入 `tempfile.TemporaryDirectory`，通过 `[sys.executable, "-m", "pytest", "-v", "--tb=short"]` 在独立子进程运行，返回结构化测试摘要与失败追踪供 Agent 自愈。
3. **AST 安全执行与路径沙箱 (`execute_python_code`, `resolve_safe_path`, `build_workspace_zip`)**：基于 AST 判断顶层表达式输出避免破坏缩进；所有文件读写通过 `Path.resolve().relative_to(workspace_root)` 限制在 `output/` 内，并支持内存流 `zipfile` 一键打包下载。
4. **增量流式追踪与遥测 (`CodeGeneratorService`)**：基于 `stream_mode="updates"` 捕获每一轮推理步数、工具调用耗时与 `usage_metadata` Token 统计，并通过 `trim_history_by_turns()` 保证对话上下文裁剪不会破坏工具调用消息对。
5. **协作式中断、补充续跑与回滚 (`AgentTaskRunner`, `SessionMemoryStore`)**：后台守护线程执行 Agent 流并通过 `threading.Event` 在节点边界响应中断请求，保留阶段成果并通过 `build_supplement_prompt()` 拼接用户新要求；`rollback_to_turn()` 实现界面与底层记忆同步回滚，彻底免去失败重发时的复制粘贴。
