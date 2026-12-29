# 代码生成与验证 Agent 技术设计文档

## 1. 整体架构设计

系统采用清晰的三层解耦架构，将界面交互、Agent 编排与工具执行彻底分离：

```mermaid
flowchart TD
    UI["交互层 (app.py): Streamlit 聊天工作台 / 动态配置 / 工作区文件预览"]
    Service["核心服务层 (src/agent.py): CodeGeneratorService / SessionMemoryStore"]
    Graph["编排引擎: LangGraph create_react_agent (stream_mode=updates)"]
    LLM["模型适配层 (src/llm.py): ChatOpenAI (兼容 OpenAI 协议)"]
    Tools["工具层 (src/tools.py): 沙箱工具集"]

    UI --> Service
    Service --> Graph
    Graph --> LLM
    Graph --> Tools
```

### 各层职责

- **交互层 (`app.py`)**：负责用户输入收集、在线参数覆盖、工具调用过程实时展示、会话重置/导出以及 `output/` 目录文件浏览与下载。
- **核心服务层 (`src/agent.py`, `src/config.py`, `src/llm.py`)**：封装不可变配置 `AgentConfig`、按配置键缓存的 ReAct Agent 实例管理、增量事件流 `AgentEvent` 转换以及多会话轮次窗口记忆 `SessionMemoryStore`。
- **工具层 (`src/tools.py`)**：通过 `create_tools()` 工厂将全部工具绑定到指定工作区目录，便于在生产运行与单元测试中实现完全隔离。

---

## 2. 核心模块与关键问题解决

### 2.1 AST 安全的子进程代码执行 (`execute_python_code`)

- **问题背景**：直接用字符串判断给代码末行补 `print(...)` 容易破坏缩进块或语法；在 Windows 下调用系统 `python` 易与当前虚拟环境不一致或触发 GBK 编码错误。
- **设计方案**：
  1. 使用 `ast.parse()` 解析源码，仅当最后一个顶层节点是 `ast.Expr` 且非 `print` 调用、非文档字符串常量、列偏移为 `0` 时，按行号安全包裹为 `print(...)`。
  2. 通过 `[sys.executable, tmp_path]` 启动独立子进程，显式注入 `PYTHONIOENCODING=utf-8` 与 `PYTHONUTF8=1`。
  3. 结合 `timeout` 超时强杀与 `max_output_chars` 输出截断，防止死循环或海量输出耗尽资源。

### 2.2 AST 确定性静态质量检查 (`check_code_quality`)

基于 Python 标准库 `ast` 对代码进行轻量级静态扫描，检查维度包括：
- 语法合法性（精确到行、列定位）
- 函数与类是否缺少文档注释 (`docstring`)
- 是否存在可变默认参数（`list` / `dict` / `set`）
- 是否使用了裸 `except:` 捕获异常
- 是否调用了 `eval()` / `exec()` 等高风险动态执行函数

### 2.3 工作区路径沙箱 (`resolve_safe_path`)

所有文件保存、读取与列举操作均通过 `resolve_safe_path(workspace_dir, raw_path)` 统一校验：
- 将路径标准化并解析绝对路径后，通过 `resolved.relative_to(workspace_root)` 强校验是否严格位于 `output/` 目录下。
- 自动拦截 `../` 路径穿越与目录外绝对路径，杜绝读取 `.env` 等敏感文件或覆盖项目源码。

### 2.4 增量流式事件与轮次安全记忆 (`CodeGeneratorService` & `SessionMemoryStore`)

- **增量流式追踪**：使用 `agent.stream(..., stream_mode="updates")` 逐节点遍历新产生的 `AIMessage` 和 `ToolMessage`，即使单轮并行触发多个工具也能完整捕获并记录耗时，避免遗漏工具结果。
- **轮次安全裁剪**：`trim_history_by_turns()` 以 `HumanMessage` 为完整轮次边界进行裁剪，严格遵守 `MAX_HISTORY_TURNS` 限制，防止上下文无限膨胀。

---

## 3. 测试与质量保障

项目在 `tests/` 目录下提供了完整的离线自动化单元测试：
- `tests/test_tools.py`：验证 Markdown 代码围栏剥离、AST 表达式包裹、缩进保留、路径穿越拦截、UTF-8 输出、超时保护、输出截断、静态质量检查与文件读写闭环。
- `tests/test_agent.py`：验证配置合法性校验、多会话隔离与轮次裁剪，并通过自定义 `_FakeToolCallingChatModel` 在无外网 API 条件下端到端验证 ReAct 工具调用事件流。
