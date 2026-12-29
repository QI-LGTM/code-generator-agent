# CodeForge AI · 智能代码生成与 TDD 工程 Agent (`code-generator-agent`)

基于 **LangGraph + LangChain + Streamlit** 构建的现代暗色工作台版 Python 代码生成与自动化验证 Agent。支持 **6+ 主流大模型厂商一键切换**、**自动化 `pytest` TDD 单元测试闭环**、**AST 静态质量扫描**、**多文件微型工程生成与 ZIP 打包下载**以及 **ReAct 推理指标遥测**。

## 核心特性

- **多厂商模型中心**：内置 **DeepSeek、智谱 GLM、通义千问 (DashScope)、Moonshot (Kimi)、硅基流动 (SiliconFlow)、OpenAI** 及自定义 OpenAI 兼容接口一键预设，并提供在线「测试 API 连通性」按钮（内置 `Accept-Encoding: gzip, deflate` 兼容处理，规避部分环境 `httpx`/`brotli` 解压冲突）。
- **自动化 TDD 单元测试工具 (`run_pytest_tests`)**：Agent 可针对生成的算法或类自动编写包含边界与异常场景的 `pytest` 测试用例，在隔离临时目录中执行并依据失败堆栈自愈修复。
- **AST 安全的子进程沙箱 (`execute_python_code`) & 静态扫描 (`check_code_quality`)**：
  - 使用 `ast.parse` 安全包裹顶层末尾表达式，强制 UTF-8 编码、超时强杀与输出截断。
  - 静态扫描语法错误、可变默认参数、裸 `except:`、高风险 `eval/exec` 与缺失文档注释。
- **多文件工程工作区 & 一键打包**：支持在 `output/` 路径沙箱内创建子目录多文件工程（`.py`/`.md`/`.json`/`.yaml`/`.toml`），拦截 `../` 路径穿越，侧边栏支持在线预览与一键 `.zip` 打包下载。
- **ReAct 增量流式事件 & 遥测面板**：完整捕获并发工具调用、每步耗时、推理步数与 Token 消耗，落实 `MAX_HISTORY_TURNS` 轮次安全裁剪。
- **人机协同中断补充 & 任意轮次回滚重试**：后台线程执行 + 协作式中断（`AgentTaskRunner`），运行中可随时点击「立即中断并补充信息」保留阶段进展继续执行；每轮对话支持「一键重试」和「回滚并编辑」，任务失败无需复制粘贴。
- **大屏全宽代码预览工作台**：独立主标签页提供工作区文件大屏预览、在线编辑保存、沙箱直跑、AST 检查以及弹窗全屏代码预览。

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env   # 或直接在网页侧边栏选择厂商并输入 API Key
streamlit run app.py
```

运行离线自动化测试：

```bash
pytest -v
```
