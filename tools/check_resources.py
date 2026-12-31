#!/usr/bin/env python3
"""检查固件 ELF 的 Flash/RAM 占用，区分固件本体与内置测试向量。"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys


def run_size(elf: pathlib.Path, size_bin: str) -> dict[str, int]:
    out = subprocess.check_output([size_bin, "--format=berkeley", str(elf)], text=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    parts = lines[-1].split()
    text, data, bss = int(parts[0]), int(parts[1]), int(parts[2])
    return {"text": text, "data": data, "bss": bss, "flash_total": text + data, "ram_total": data + bss}


def symbol_sizes(elf: pathlib.Path, nm_bin: str) -> dict[str, int]:
    out = subprocess.check_output([nm_bin, "-S", "--size-sort", str(elf)], text=True)
    sizes: dict[str, int] = {}
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 4:
            try:
                sizes[parts[3]] = int(parts[1], 16)
            except ValueError:
                pass
    return sizes


def read_uart_runtime_metrics(uart_log: pathlib.Path | None) -> tuple[int | None, int | None, int | None, int | None]:
    if not uart_log or not uart_log.exists():
        return None, None, None, None
    arena_used = arena_size = stack_peak = stack_size = None
    for ln in uart_log.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if obj.get("boot") is True:
            if "arena_used" in obj:
                arena_used = obj.get("arena_used")
                arena_size = obj.get("arena_size")
            if "stack_size" in obj:
                stack_size = obj.get("stack_size")
        if obj.get("done") is True or obj.get("ctrl_ack") is True:
            if isinstance(obj.get("stack_peak"), int):
                stack_peak = max(stack_peak or 0, int(obj["stack_peak"]))
            if isinstance(obj.get("stack_size"), int):
                stack_size = int(obj["stack_size"])
    return arena_used, arena_size, stack_peak, stack_size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elf", type=pathlib.Path, required=True)
    ap.add_argument("--uart-log", type=pathlib.Path)
    ap.add_argument("--size-bin", default="arm-none-eabi-size")
    ap.add_argument("--nm-bin", default="arm-none-eabi-nm")
    ap.add_argument("--max-flash-fw", type=int, default=256 * 1024, help="固件本体（不含测试向量）Flash 上限")
    ap.add_argument("--max-flash-total", type=int, default=1024 * 1024, help="总 Flash 上限")
    ap.add_argument("--max-ram", type=int, default=64 * 1024, help="总 RAM 上限")
    ap.add_argument("--max-arena", type=int, default=8 * 1024, help="TFLM tensor arena 实际占用上限")
    ap.add_argument("--max-stack", type=int, default=6 * 1024, help="8 KB 主栈高水印峰值上限（默认 6,144 B = 75%）")
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    sz = run_size(args.elf, args.size_bin)
    syms = symbol_sizes(args.elf, args.nm_bin)
    tv_bytes = (syms.get("g_test_vectors", 0)
                + syms.get("g_test_labels", 0)
                + syms.get("g_test_scenarios", 0))
    model_bytes = syms.get("g_model_data", 0)
    flash_fw = sz["flash_total"] - tv_bytes
    arena_used, arena_size, stack_peak, stack_size = read_uart_runtime_metrics(args.uart_log)

    checks = [
        {"name": "flash_firmware_bytes", "value": flash_fw, "limit": args.max_flash_fw, "ok": flash_fw <= args.max_flash_fw},
        {"name": "flash_total_bytes", "value": sz["flash_total"], "limit": args.max_flash_total, "ok": sz["flash_total"] <= args.max_flash_total},
        {"name": "ram_total_bytes", "value": sz["ram_total"], "limit": args.max_ram, "ok": sz["ram_total"] <= args.max_ram},
    ]
    if arena_used is not None:
        checks.append({"name": "arena_used_bytes", "value": arena_used, "limit": args.max_arena, "ok": arena_used <= args.max_arena})
    if stack_peak is not None:
        checks.append({"name": "stack_peak_bytes", "value": stack_peak, "limit": args.max_stack, "ok": 0 < stack_peak <= args.max_stack})

    report = {
        "elf": str(args.elf),
        "sections": sz,
        "flash_firmware_bytes": flash_fw,
        "test_vectors_bytes": tv_bytes,
        "model_bytes": model_bytes,
        "ram_total_bytes": sz["ram_total"],
        "arena_used_bytes": arena_used,
        "arena_size_bytes": arena_size,
        "stack_peak_bytes": stack_peak,
        "stack_size_bytes": stack_size,
        "checks": checks,
        "passed": all(c["ok"] for c in checks),
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
