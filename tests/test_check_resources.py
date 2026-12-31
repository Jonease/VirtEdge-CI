"""tools/check_resources.py 正向与负向门禁测试。

使用轻量 stub 替代 arm-none-eabi-size / arm-none-eabi-nm，保证在无 ARM 工具链环境下也能运行。
"""
from __future__ import annotations

import json
import os
import pathlib
import stat
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_SCRIPT = ROOT / "tools" / "check_resources.py"


def _make_stub(path: pathlib.Path, content: str) -> pathlib.Path:
    path.write_text(f"#!/usr/bin/env bash\ncat <<'EOF'\n{content}\nEOF\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _run_check(tmp_path: pathlib.Path, *, text: int = 676460, data: int = 88, bss: int = 25672,
               tv_vec: int = 614400, tv_lab: int = 300, tv_sc: int = 300, model: int = 9304,
               arena_used: int = 2260, stack_peak: int = 2400, extra=()):
    elf = tmp_path / "dummy.elf"
    elf.write_bytes(b"")
    size_bin = _make_stub(
        tmp_path / "stub_size.sh",
        f"   text    data     bss     dec     hex filename\n"
        f" {text}      {data}   {bss}  {text + data + bss}  0 dummy.elf",
    )
    nm_bin = _make_stub(
        tmp_path / "stub_nm.sh",
        f"08010000 {model:08x} R g_model_data\n"
        f"08020000 {tv_lab:08x} R g_test_labels\n"
        f"08020200 {tv_sc:08x} R g_test_scenarios\n"
        f"08030000 {tv_vec:08x} R g_test_vectors",
    )
    uart = tmp_path / "uart.jsonl"
    uart.write_text(
        json.dumps({"boot": True, "arena_used": arena_used, "arena_size": 3072, "stack_size": 8192}) + "\n"
        + json.dumps({"done": True, "n": 300, "stack_peak": stack_peak, "stack_size": 8192}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "res.json"
    proc = subprocess.run(
        [sys.executable, str(RES_SCRIPT),
         "--elf", str(elf), "--uart-log", str(uart),
         "--size-bin", str(size_bin), "--nm-bin", str(nm_bin),
         "--out", str(out), *extra],
        capture_output=True, text=True,
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    checks = {c["name"]: c for c in report["checks"]}
    return proc.returncode, report, checks


def test_resources_happy_path(tmp_path):
    rc, rep, checks = _run_check(tmp_path)
    assert rc == 0
    assert rep["passed"] is True
    assert rep["test_vectors_bytes"] == 614400 + 300 + 300
    assert rep["flash_firmware_bytes"] == (676460 + 88) - 615000
    assert rep["ram_total_bytes"] == 88 + 25672
    assert rep["arena_used_bytes"] == 2260
    assert rep["stack_peak_bytes"] == 2400
    assert all(c["ok"] for c in checks.values())


def test_negative_firmware_flash_over_budget(tmp_path):
    # 固件本体 Flash 超出 256 KB 门限
    rc, rep, checks = _run_check(tmp_path, text=615000 + 300_000)
    assert rc == 1
    assert rep["passed"] is False
    assert checks["flash_firmware_bytes"]["ok"] is False


def test_negative_total_flash_over_budget(tmp_path):
    rc, rep, checks = _run_check(tmp_path, text=1_100_000, tv_vec=1_050_000)
    assert rc == 1
    assert checks["flash_total_bytes"]["ok"] is False


def test_negative_ram_over_budget(tmp_path):
    rc, rep, checks = _run_check(tmp_path, bss=70_000)
    assert rc == 1
    assert checks["ram_total_bytes"]["ok"] is False


def test_negative_arena_over_budget(tmp_path):
    rc, rep, checks = _run_check(tmp_path, arena_used=9000)
    assert rc == 1
    assert checks["arena_used_bytes"]["ok"] is False


def test_negative_stack_over_budget(tmp_path):
    rc, rep, checks = _run_check(tmp_path, stack_peak=7000)
    assert rc == 1
    assert rep["passed"] is False
    assert checks["stack_peak_bytes"]["ok"] is False
