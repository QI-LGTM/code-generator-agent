# 代码生成与验证 Agent (`code-generator-agent`)

基于 **LangGraph + LangChain + Streamlit** 实现的 Python 代码生成与自动化验证 Agent。系统通过 ReAct 推理循环自动编写代码、执行 AST 静态质量检查、在独立 UTF-8 子进程沙箱中运行验证，并支持工作区文件安全读写与多轮会话管理。

## 核心特性

- **ReAct 工具调用闭环**：推理 → 选择工具 → 执行观察 → 失败自动修正 → 输出最终代码与说明。
- **AST 安全的子进程沙箱 (`execute_python_code`)**：
  - 使用 `sys.executable` 与强制 UTF-8 编码隔离运行代码，自带超时终止与输出截断保护。
  - 通过 `ast.parse` 安全识别顶层末尾表达式并输出，避免破坏代码缩进或语法。
- **确定性静态质量检查 (`check_code_quality`)**：基于 Python `ast` 检查语法错误、裸 `except:`、可变默认参数、高风险 `eval/exec` 调用及缺失文档注释。
- **工作区路径沙箱 (`save_code_to_file` / `read_file` / `list_workspace_files`)**：所有文件读写严格限定在 `output/` 目录内，通过 `Path.resolve()` 拦截 `../` 路径穿越与敏感文件读取。
- **完整流式事件与窗口记忆**：基于 `stream_mode="updates"` 捕获全部并发工具调用与执行结果；按完整对话轮次裁剪上下文（`MAX_HISTORY_TURNS`），支持对话导出为 Markdown。
- **Streamlit 可视化工作台**：支持侧边栏在线切换模型参数、快捷示例场景、工具调用卡片持久化展示以及 `output/` 文件预览与下载。

## 项目结构

```text
code-generator-agent/
├── app.py                   # Streamlit Web 工作台入口
├── src/
│   ├── __init__.py
│   ├── config.py            # AgentConfig 不可变配置加载与校验
│   ├── llm.py               # OpenAI 协议兼容 ChatOpenAI 工厂
│   ├── tools.py             # 沙箱执行、AST 静态检查与工作区文件工具集
│   └── agent.py             # LangGraph ReAct 编排、事件流与多会话记忆管理
├── tests/
│   ├── test_tools.py        # 工具层单元测试（含安全与边界回归测试）
│   └── test_agent.py        # 配置、记忆裁剪与 Mock LLM Agent 链路测试
├── output/                  # 工作区代码输出目录
├── .env.example             # 脱敏环境变量模板
├── requirements.txt         # 依赖清单
├── Design.md                # 技术设计文档
└── README.md                # 项目说明文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

将 `.env.example` 复制为 `.env` 并填入你的 API Key（支持智谱 GLM、通义千问、DeepSeek、OpenAI 等兼容 OpenAI 协议的接口）：

```bash
cp .env.example .env
```

> 也可直接在启动后的 Streamlit 左侧边栏中输入 API Key 与模型名称。

### 3. 启动 Web 工作台

```bash
streamlit run app.py
```

启动后访问 `http://localhost:8501` 即可使用。

### 4. 运行自动化测试

```bash
pytest -v
```
