"""Unit tests for sandboxed execution, TDD pytest runner, AST checks, and multi-file workspace I/O."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from src.config import PROVIDER_PRESETS, detect_provider_preset
from src.tools import (
    analyze_code_quality,
    build_workspace_zip,
    create_tools,
    prepare_code_for_execution,
    resolve_safe_path,
    run_pytest_suite,
    run_python_code,
    strip_markdown_fences,
)


def test_provider_presets_detection():
    assert "DeepSeek" in PROVIDER_PRESETS
    assert detect_provider_preset("https://api.deepseek.com") == "DeepSeek"
    assert detect_provider_preset("https://open.bigmodel.cn/api/paas/v4/") == "智谱 GLM"
    assert detect_provider_preset("https://dashscope.aliyuncs.com/compatible-mode/v1") == "通义千问 (DashScope)"
    assert detect_provider_preset("https://custom.internal/v1") == "自定义 (OpenAI 兼容)"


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
    assert prepare_code_for_execution(code) == code


def test_prepare_code_preserves_existing_print_and_syntax_errors():
    code_with_print = "print('hello')"
    assert prepare_code_for_execution(code_with_print) == code_with_print

    broken_code = "def broken(:\n    pass"
    assert prepare_code_for_execution(broken_code) == broken_code


def test_resolve_safe_path_blocks_traversal(tmp_path: Path):
    workspace = tmp_path / "output"
    workspace.mkdir()

    safe = resolve_safe_path(workspace, "todo_app/models.py")
    assert safe == (workspace / "todo_app" / "models.py").resolve()

    with pytest.raises(ValueError, match="安全拦截"):
        resolve_safe_path(workspace, "../.env")


def test_run_python_code_success_utf8_timeout_and_truncation(tmp_path: Path):
    ok = run_python_code("print('你好，Python 沙箱！')", workspace_dir=tmp_path, timeout=5)
    assert "执行成功" in ok and "你好，Python 沙箱！" in ok

    timed_out = run_python_code("import time\ntime.sleep(3)", workspace_dir=tmp_path, timeout=1)
    assert "执行超时" in timed_out

    truncated = run_python_code("print('A' * 2000)", workspace_dir=tmp_path, timeout=5, max_output_chars=300)
    assert "已截断" in truncated


def test_run_pytest_suite_pass_and_fail():
    src = "def add(a: int, b: int) -> int:\n    return a + b\n"
    test_ok = "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n"
    res_ok = run_pytest_suite(src, test_ok, timeout=15)
    assert "全部通过" in res_ok

    test_bad = "from solution import add\ndef test_bad():\n    assert add(2, 2) == 5\n"
    res_fail = run_pytest_suite(src, test_bad, timeout=15)
    assert "存在失败" in res_fail


def test_analyze_code_quality_detects_issues_and_clean_code():
    bad_code = "def risky(items=[]):\n    try:\n        return eval('1+1')\n    except:\n        return items\n"
    report = analyze_code_quality(bad_code)
    assert "可变对象作为默认参数" in report
    assert "裸 `except:`" in report
    assert "eval()" in report

    good_code = 'def add(a: int, b: int) -> int:\n    """Add."""\n    return a + b\n'
    assert "未发现明显规范或安全问题" in analyze_code_quality(good_code)


def test_multifile_workspace_and_zip_export(tmp_path: Path):
    tools = {t.name: t for t in create_tools(workspace_dir=tmp_path)}

    assert "output/mini/app.py" in tools["save_code_to_file"].invoke({"code": "print(1)\n", "filename": "mini/app.py"})
    assert "output/mini/README.md" in tools["save_code_to_file"].invoke({"code": "# Mini\n", "filename": "mini/README.md"})
    # Create a __pycache__/.pyc file and verify it is excluded from listing and zip export
    pycache = tmp_path / "mini" / "__pycache__"
    pycache.mkdir(parents=True)
    (pycache / "app.cpython-313.pyc").write_bytes(b"fake_pyc")

    listed = tools["list_workspace_files"].invoke({})
    assert "output/mini/app.py" in listed
    assert ".pyc" not in listed
    assert "print(1)" in tools["read_file"].invoke({"file_path": "mini/app.py"})
    assert "安全拦截" in tools["read_file"].invoke({"file_path": "../.env"})

    zip_bytes = build_workspace_zip(tmp_path)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "mini/app.py" in names
        assert "mini/README.md" in names
        assert not any(n.endswith(".pyc") for n in names)
