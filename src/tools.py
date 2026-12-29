"""Sandboxed tools for code execution, TDD pytest verification, AST checks, and multi-file workspace I/O."""

from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import List

from langchain_core.tools import BaseTool, tool

MAX_READ_FILE_BYTES = 100 * 1024  # 100 KB
ALLOWED_TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}

_CODE_FENCE_RE = re.compile(r"^\s*```(?:python|py|markdown|md|json|yaml|txt)?\s*\n(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def strip_markdown_fences(code: str) -> str:
    """Remove surrounding Markdown code fences if present."""
    text = code.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return code


def prepare_code_for_execution(code: str) -> str:
    """Safely wrap a trailing standalone top-level expression with print() using AST."""
    cleaned = strip_markdown_fences(code)
    if not cleaned.strip():
        return cleaned

    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return cleaned

    if not tree.body:
        return cleaned

    last_node = tree.body[-1]
    if not isinstance(last_node, ast.Expr):
        return cleaned

    if isinstance(last_node.value, ast.Constant) and isinstance(last_node.value.value, str):
        return cleaned
    if (
        isinstance(last_node.value, ast.Call)
        and isinstance(last_node.value.func, ast.Name)
        and last_node.value.func.id == "print"
    ):
        return cleaned

    lines = cleaned.splitlines(keepends=True)
    start_line = last_node.lineno - 1
    end_line = (last_node.end_lineno or last_node.lineno) - 1
    if start_line < 0 or end_line >= len(lines) or last_node.col_offset != 0:
        return cleaned

    expr_source = "".join(lines[start_line : end_line + 1]).strip()
    prefix = "".join(lines[:start_line])
    return f"{prefix}print({expr_source})\n"


def resolve_safe_path(workspace_dir: Path, raw_path: str) -> Path:
    """Resolve a user/LLM-provided path strictly inside workspace_dir."""
    cleaned = (raw_path or "").strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("文件名不能为空。")

    workspace_root = workspace_dir.resolve()
    workspace_name = workspace_root.name

    if cleaned.startswith(f"{workspace_name}/"):
        cleaned = cleaned[len(workspace_name) + 1 :]

    candidate = Path(cleaned)
    resolved = candidate.resolve() if candidate.is_absolute() else (workspace_root / candidate).resolve()

    try:
        resolved.relative_to(workspace_root)
    except ValueError as exc:
        raise ValueError(f"安全拦截：路径 '{raw_path}' 超出工作区目录 '{workspace_name}/'。") from exc

    return resolved


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate long stdout/stderr output cleanly."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [输出过长，已截断剩余 {omitted} 个字符]"


def _is_visible_workspace_file(path: Path) -> bool:
    """Return True if path is a real user-visible workspace file (excluding .gitkeep and __pycache__)."""
    if not path.is_file() or path.name == ".gitkeep":
        return False
    if "__pycache__" in path.parts or path.suffix.lower() in {".pyc", ".pyo"}:
        return False
    return True


def build_workspace_zip(workspace_dir: Path) -> bytes:
    """Package all saved files in workspace_dir into an in-memory ZIP archive."""
    buf = io.BytesIO()
    workspace_root = workspace_dir.resolve()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if workspace_root.exists():
            for file_path in sorted(workspace_root.rglob("*")):
                if _is_visible_workspace_file(file_path):
                    arcname = file_path.relative_to(workspace_root).as_posix()
                    zf.write(file_path, arcname=arcname)
    return buf.getvalue()


def run_python_code(
    code: str,
    workspace_dir: Path,
    timeout: int = 10,
    max_output_chars: int = 8000,
) -> str:
    """Execute Python code in an isolated UTF-8 subprocess with timeout protection."""
    prepared_code = prepare_code_for_execution(code)
    if not prepared_code.strip():
        return "执行失败：代码内容为空。"

    workspace_dir.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    start_ts = time.perf_counter()

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
            dir=str(workspace_dir),
        ) as tmp_file:
            tmp_file.write(prepared_code)
            tmp_path = Path(tmp_file.name)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        completed = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            cwd=str(workspace_dir),
            env=env,
        )
        elapsed_ms = int((time.perf_counter() - start_ts) * 1000)

        stdout = truncate_output(completed.stdout.strip(), max_output_chars)
        stderr = truncate_output(completed.stderr.strip(), max_output_chars)

        if completed.returncode == 0:
            if stdout:
                return f"执行成功（耗时 {elapsed_ms} ms）\n标准输出：\n{stdout}"
            return f"执行成功（耗时 {elapsed_ms} ms），无标准输出。"

        parts = [f"执行失败（退出码 {completed.returncode}，耗时 {elapsed_ms} ms）"]
        if stdout:
            parts.append(f"标准输出：\n{stdout}")
        if stderr:
            parts.append(f"错误输出：\n{stderr}")
        return "\n".join(parts)

    except subprocess.TimeoutExpired:
        return f"执行超时（超过 {timeout} 秒），子进程已被强制终止。"
    except Exception as exc:  # pragma: no cover
        return f"工具内部错误：{exc}"
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_pytest_suite(
    code: str,
    test_code: str,
    module_name: str = "solution",
    timeout: int = 15,
    max_output_chars: int = 8000,
) -> str:
    """Run pytest against provided implementation code and test code in an isolated temp directory."""
    clean_code = strip_markdown_fences(code)
    clean_test = strip_markdown_fences(test_code)
    if not clean_code.strip() or not clean_test.strip():
        return "TDD 测试失败：源代码或测试代码为空。"

    safe_mod = re.sub(r"[^a-zA-Z0-9_]", "_", module_name.replace(".py", "")) or "solution"
    start_ts = time.perf_counter()

    try:
        with tempfile.TemporaryDirectory(prefix="agent_tdd_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            (tmp_root / f"{safe_mod}.py").write_text(clean_code, encoding="utf-8")
            test_file = tmp_root / f"test_{safe_mod}.py"
            test_file.write_text(clean_test, encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(tmp_root)

            completed = subprocess.run(
                [sys.executable, "-m", "pytest", "-v", "--tb=short", str(test_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=str(tmp_root),
                env=env,
            )
            elapsed_ms = int((time.perf_counter() - start_ts) * 1000)
            output = truncate_output((completed.stdout + "\n" + completed.stderr).strip(), max_output_chars)

            if completed.returncode == 0:
                return f"TDD pytest 全部通过（耗时 {elapsed_ms} ms）\n{output}"
            return f"TDD pytest 存在失败（退出码 {completed.returncode}，耗时 {elapsed_ms} ms）\n{output}"

    except subprocess.TimeoutExpired:
        return f"TDD pytest 执行超时（超过 {timeout} 秒），测试进程已被终止。"
    except Exception as exc:  # pragma: no cover
        return f"TDD pytest 工具异常：{exc}"


def analyze_code_quality(code: str) -> str:
    """Run deterministic AST-based static quality checks on Python code."""
    cleaned = strip_markdown_fences(code)
    if not cleaned.strip():
        return "静态检查失败：代码内容为空。"

    try:
        tree = ast.parse(cleaned)
    except SyntaxError as exc:
        return f"语法错误（第 {exc.lineno} 行，第 {exc.offset} 列）：{exc.msg}"

    findings: List[str] = []
    func_count = 0
    class_count = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_count += 1
            if not ast.get_docstring(node):
                findings.append(f"[建议] 第 {node.lineno} 行函数 `{node.name}` 缺少文档注释 (docstring)")

            all_defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for default_expr in all_defaults:
                if isinstance(default_expr, (ast.List, ast.Dict, ast.Set)):
                    findings.append(
                        f"[警告] 第 {node.lineno} 行函数 `{node.name}` 使用了可变对象作为默认参数"
                    )
                    break

        elif isinstance(node, ast.ClassDef):
            class_count += 1
            if not ast.get_docstring(node):
                findings.append(f"[建议] 第 {node.lineno} 行类 `{node.name}` 缺少文档注释 (docstring)")

        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append(f"[警告] 第 {node.lineno} 行使用了裸 `except:`，建议捕获具体异常类型")

        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec"}:
                findings.append(f"[安全] 第 {node.lineno} 行调用了高风险动态执行函数 `{node.func.id}()`")

    line_count = len(cleaned.splitlines())
    summary = f"语法检查通过（共 {line_count} 行，{class_count} 个类，{func_count} 个函数）。"
    if not findings:
        return f"{summary}\n静态质量检查未发现明显规范或安全问题。"

    report_lines = [summary, f"发现 {len(findings)} 项改进建议："]
    report_lines.extend(f"- {item}" for item in findings)
    return "\n".join(report_lines)


def create_tools(
    workspace_dir: Path,
    code_timeout: int = 10,
    max_output_chars: int = 8000,
) -> List[BaseTool]:
    """Create a set of sandboxed LangChain tools bound to a specific workspace."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    @tool
    def execute_python_code(code: str) -> str:
        """在独立子进程中执行 Python 代码并返回标准输出或报错信息。

        当需要快速运行脚本、验证输出或调试报错时调用此工具。
        参数:
            code: 要执行的完整 Python 代码字符串。
        """
        return run_python_code(
            code=code,
            workspace_dir=workspace_dir,
            timeout=code_timeout,
            max_output_chars=max_output_chars,
        )

    @tool
    def run_pytest_tests(code: str, test_code: str, module_name: str = "solution") -> str:
        """在隔离沙箱中对目标代码执行自动化 pytest 单元测试（TDD 验证）。

        参数:
            code: 被测模块源代码，将保存为 `<module_name>.py`。
            test_code: pytest 测试代码（需从 `<module_name>` 导入被测函数/类并编写 `test_*` 函数）。
            module_name: 模块名（默认 `solution`）。
        """
        return run_pytest_suite(
            code=code,
            test_code=test_code,
            module_name=module_name,
            timeout=max(code_timeout, 15),
            max_output_chars=max_output_chars,
        )

    @tool
    def check_code_quality(code: str) -> str:
        """对 Python 代码进行基于 AST 的静态语法、规范与常见缺陷检查。

        参数:
            code: 要检查的 Python 代码字符串。
        """
        return analyze_code_quality(code)

    @tool
    def save_code_to_file(code: str, filename: str = "") -> str:
        """将代码或项目文档保存到工作区 output/ 目录中（支持多文件子目录路径如 `todo_app/models.py`、`todo_app/README.md`）。

        参数:
            code: 要保存的文件内容。
            filename: 目标相对路径（可选，不填则自动生成 `.py` 文件；支持 `.py/.md/.txt/.json/.yaml/.toml`）。
        """
        cleaned = strip_markdown_fences(code)
        target_name = filename.strip() if filename else f"code_{uuid.uuid4().hex[:8]}.py"
        suffix = Path(target_name).suffix.lower()
        if not suffix:
            target_name += ".py"
        elif suffix not in ALLOWED_TEXT_SUFFIXES:
            return f"保存失败：不支持的文件后缀 `{suffix}`，允许的后缀：{', '.join(sorted(ALLOWED_TEXT_SUFFIXES))}。"

        try:
            file_path = resolve_safe_path(workspace_dir, target_name)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(cleaned, encoding="utf-8")
            rel_path = file_path.relative_to(workspace_dir.resolve())
            return f"文件已安全保存到工作区：output/{rel_path.as_posix()}"
        except Exception as exc:
            return f"保存失败：{exc}"

    @tool
    def read_file(file_path: str) -> str:
        """读取工作区 output/ 目录内的文本文件内容。

        参数:
            file_path: 工作区内的相对文件路径（例如 `sum.py` 或 `todo_app/models.py`）。
        """
        try:
            resolved = resolve_safe_path(workspace_dir, file_path)
        except ValueError as exc:
            return str(exc)

        if not resolved.exists() or not resolved.is_file():
            return f"文件不存在：{file_path}"

        if resolved.stat().st_size > MAX_READ_FILE_BYTES:
            return f"文件过大（超过 {MAX_READ_FILE_BYTES // 1024} KB），已拦截读取以防止上下文溢出。"

        try:
            content = resolved.read_text(encoding="utf-8")
            rel_path = resolved.relative_to(workspace_dir.resolve())
            return f"文件内容（output/{rel_path.as_posix()}）：\n\n{content}"
        except UnicodeDecodeError:
            return "无法读取：文件不是 UTF-8 编码文本文件。"
        except Exception as exc:
            return f"读取失败：{exc}"

    @tool
    def list_workspace_files() -> str:
        """列出工作区 output/ 目录中当前已保存的所有文件及其大小。"""
        workspace_root = workspace_dir.resolve()
        if not workspace_root.exists():
            return "工作区目录为空。"

        files = sorted(p for p in workspace_root.rglob("*") if _is_visible_workspace_file(p))
        if not files:
            return "工作区 output/ 中暂无已保存的文件。"

        lines = [f"工作区共有 {len(files)} 个文件："]
        for path in files:
            rel = path.relative_to(workspace_root).as_posix()
            lines.append(f"- output/{rel} ({path.stat().st_size} bytes)")
        return "\n".join(lines)

    return [
        execute_python_code,
        run_pytest_tests,
        check_code_quality,
        save_code_to_file,
        read_file,
        list_workspace_files,
    ]
