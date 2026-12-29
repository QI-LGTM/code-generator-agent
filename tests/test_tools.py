"""Unit tests for sandboxed execution, AST static checks, and workspace file tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools import (
    analyze_code_quality,
    create_tools,
    prepare_code_for_execution,
    resolve_safe_path,
    run_python_code,
    strip_markdown_fences,
)


def test_strip_markdown_fences():
    fenced = "```python\nx = 1 + 2\nprint(x)\n```"
    assert strip_markdown_fences(fenced) == "x = 1 + 2\nprint(x)"
    assert strip_markdown_fences("x = 1") == "x = 1"


def test_prepare_code_wraps_trailing_top_level_expression():
    code = "a = 3\nb = 4\na + b"
    prepared = prepare_code_for_execution(code)
    assert prepared.strip().endswith("print(a + b)")


def test_prepare_code_does_not_corrupt_indented_block():
    code = "nums = []\nfor i in range(3):\n    nums.append(i)\n"
    prepared = prepare_code_for_execution(code)
    # Must remain valid Python without stripping indentation
    assert prepared == code


def test_prepare_code_preserves_existing_print_and_syntax_errors():
    code_with_print = "print('hello')"
    assert prepare_code_for_execution(code_with_print) == code_with_print

    broken_code = "def broken(:\n    pass"
    assert prepare_code_for_execution(broken_code) == broken_code


def test_resolve_safe_path_blocks_traversal(tmp_path: Path):
    workspace = tmp_path / "output"
    workspace.mkdir()

    safe = resolve_safe_path(workspace, "demo.py")
    assert safe == (workspace / "demo.py").resolve()

    safe_with_prefix = resolve_safe_path(workspace, "output/demo.py")
    assert safe_with_prefix == (workspace / "demo.py").resolve()

    with pytest.raises(ValueError, match="安全拦截"):
        resolve_safe_path(workspace, "../.env")

    with pytest.raises(ValueError, match="安全拦截"):
        resolve_safe_path(workspace, "../../app.py")


def test_run_python_code_success_and_utf8(tmp_path: Path):
    result = run_python_code("print('你好，Python 沙箱！')", workspace_dir=tmp_path, timeout=5)
    assert "执行成功" in result
    assert "你好，Python 沙箱！" in result


def test_run_python_code_timeout(tmp_path: Path):
    result = run_python_code("import time\ntime.sleep(3)", workspace_dir=tmp_path, timeout=1)
    assert "执行超时" in result


def test_run_python_code_truncates_large_output(tmp_path: Path):
    result = run_python_code("print('A' * 2000)", workspace_dir=tmp_path, timeout=5, max_output_chars=300)
    assert "已截断" in result


def test_analyze_code_quality_detects_issues():
    bad_code = """
def risky(items=[]):
    try:
        return eval("1 + 1")
    except:
        return items
"""
    report = analyze_code_quality(bad_code)
    assert "可变对象作为默认参数" in report
    assert "裸 `except:`" in report
    assert "eval()" in report
    assert "缺少文档注释" in report


def test_analyze_code_quality_clean_code():
    good_code = '''
def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b
'''
    report = analyze_code_quality(good_code)
    assert "未发现明显规范或安全问题" in report


def test_workspace_file_tools_roundtrip(tmp_path: Path):
    tools = {t.name: t for t in create_tools(workspace_dir=tmp_path)}

    save_msg = tools["save_code_to_file"].invoke({"code": "print(42)\n", "filename": "answer"})
    assert "output/answer.py" in save_msg

    list_msg = tools["list_workspace_files"].invoke({})
    assert "output/answer.py" in list_msg

    read_msg = tools["read_file"].invoke({"file_path": "answer.py"})
    assert "print(42)" in read_msg

    blocked_msg = tools["read_file"].invoke({"file_path": "../.env"})
    assert "安全拦截" in blocked_msg
