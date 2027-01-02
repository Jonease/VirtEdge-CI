#!/usr/bin/env python3
"""生成带基线 Δ 对比的虚拟 HIL Markdown 报告（供 GitHub Actions Job Summary 与 PR 自动评论复用）。

仅使用 Python 标准库。即使部分前置步骤失败缺失 JSON，也能安全渲染已有结果并高亮失败门禁。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

COMMENT_MARKER = "<!-- virtedge-hil-report -->"


def _load(path: pathlib.Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def fmt_delta(cur: float | int | None, base: float | int | None, unit: str = "", integer: bool = True) -> str:
    if cur is None or base is None:
        return "—"
    diff = cur - base
    if integer:
        diff_s = f"{int(round(diff)):+,d}"
    else:
        diff_s = f"{diff:+.1f}"
    suffix = f" {unit}" if unit else ""
    if base != 0:
        pct = diff * 100.0 / base
        return f"{diff_s}{suffix} ({pct:+.2f}%)"
    return f"{diff_s}{suffix}"


def _fmt_opt(val: float | int | None, unit: str, prefix: str = "") -> str:
    if val is None:
        return "—"
    return f"{prefix}{int(round(val)):,} {unit}"


def _status_badge(ok: bool | None) -> str:
    if ok is None:
        return "—"
    return "PASS" if ok else "**FAIL**"


def render_report(
    resources: dict | None,
    evaluation: dict | None,
    baseline: dict | None,
    e2e_mqtt: dict | None = None,
    e2e_stream: dict | None = None,
    commit: str | None = None,
) -> str:
    base = baseline or (evaluation.get("baseline") if evaluation else None) or {}

    failed_checks: list[str] = []
    if resources:
        for c in resources.get("checks", []):
            if not c.get("ok", True):
                failed_checks.append(f"`resources.{c['name']}`: {c.get('value')} (门限 ≤ {c.get('limit')})")
    if evaluation:
        for c in evaluation.get("checks", []):
            if not c.get("ok", True):
                if "value" in c and "limit" in c:
                    failed_checks.append(f"`eval.{c['name']}`: {c['value']} (门限 {c['limit']})")
                else:
                    failed_checks.append(f"`eval.{c['name']}`")
    if e2e_mqtt is not None and not e2e_mqtt.get("passed", False):
        failed_checks.append(
            f"`e2e_mqtt`: 收到 {e2e_mqtt.get('inference_received')}/{e2e_mqtt.get('inference_expected')} "
            f"(boot={e2e_mqtt.get('boot_received')}, summary={e2e_mqtt.get('summary_received')})"
        )
    if e2e_stream is not None and not e2e_stream.get("passed", False):
        failed_checks.append(
            f"`e2e_stream`: 收到 {e2e_stream.get('stream_received')}/{e2e_stream.get('stream_sent')} "
            f"(crc_rejected={e2e_stream.get('crc_error_rejected')}, max_q_diff={e2e_stream.get('max_q_out_diff')})"
        )

    all_present_ok = (
        (resources is None or resources.get("passed", False))
        and (evaluation is None or evaluation.get("passed", False))
        and (e2e_mqtt is None or e2e_mqtt.get("passed", False))
        and (e2e_stream is None or e2e_stream.get("passed", False))
        and (resources is not None or evaluation is not None)
    )

    lines = [COMMENT_MARKER, "## VirtEdge-CI 虚拟 HIL 对比报告", ""]
    meta_parts = [f"**总体结果：{'PASS' if all_present_ok else 'FAIL'}**"]
    if commit:
        meta_parts.append(f"提交：`{commit[:7]}`")
    if evaluation and evaluation.get("boot"):
        boot = evaluation["boot"]
        meta_parts.append(f"时钟源：`{boot.get('clk', '?')}` @ {boot.get('cpu_hz', 168_000_000) / 1e6:.0f} MHz")
    lines.append(" · ".join(meta_parts))
    lines.append("")

    if failed_checks:
        lines.append("### 失败门禁")
        lines.append("")
        for item in failed_checks:
            lines.append(f"- {item}")
        lines.append("")

    # 1. 资源与性能相对基线对比表
    res_checks = {c["name"]: c for c in (resources or {}).get("checks", [])}
    eval_checks = {c["name"]: c for c in (evaluation or {}).get("checks", [])}
    lat = (evaluation or {}).get("latency", {})
    golden = (evaluation or {}).get("golden_alignment", {})

    lines.extend([
        "### 资源与周期对比（vs `tools/baseline.json`）",
        "",
        "| 指标 | 当前值 | 基线 | 变化 (Δ) | 门限 | 状态 |",
        "|---|---:|---:|---:|---:|:---:|",
    ])

    if resources:
        fw_flash = resources.get("flash_firmware_bytes")
        fw_ck = res_checks.get("flash_firmware_bytes", {})
        lines.append(
            f"| 固件本体 Flash（不含测试向量） | {_fmt_opt(fw_flash, 'B')} | "
            f"{_fmt_opt(base.get('flash_firmware_bytes'), 'B')} | "
            f"{fmt_delta(fw_flash, base.get('flash_firmware_bytes'), 'B')} | "
            f"{_fmt_opt(fw_ck.get('limit'), 'B', '≤ ')} | "
            f"{_status_badge(fw_ck.get('ok'))} |"
        )
        ram = resources.get("ram_total_bytes")
        ram_ck = res_checks.get("ram_total_bytes", {})
        lines.append(
            f"| 总 RAM（data+bss） | {_fmt_opt(ram, 'B')} | "
            f"{_fmt_opt(base.get('ram_total_bytes'), 'B')} | "
            f"{fmt_delta(ram, base.get('ram_total_bytes'), 'B')} | "
            f"{_fmt_opt(ram_ck.get('limit'), 'B', '≤ ')} | "
            f"{_status_badge(ram_ck.get('ok'))} |"
        )
        arena = resources.get("arena_used_bytes")
        if arena is not None:
            arena_ck = res_checks.get("arena_used_bytes", {})
            lines.append(
                f"| TFLM Arena 实占 | {arena:,} / {resources.get('arena_size_bytes', 0):,} B | "
                f"{_fmt_opt(base.get('arena_used_bytes'), 'B')} | "
                f"{fmt_delta(arena, base.get('arena_used_bytes'), 'B')} | "
                f"{_fmt_opt(arena_ck.get('limit'), 'B', '≤ ')} | "
                f"{_status_badge(arena_ck.get('ok'))} |"
            )
        stack_peak = resources.get("stack_peak_bytes")
        if stack_peak is not None:
            stack_ck = res_checks.get("stack_peak_bytes", {})
            lines.append(
                f"| 主栈高水印峰值 (Stack HWM) | {stack_peak:,} / {resources.get('stack_size_bytes', 8192):,} B | "
                f"{_fmt_opt(base.get('stack_peak_bytes'), 'B')} | "
                f"{fmt_delta(stack_peak, base.get('stack_peak_bytes'), 'B')} | "
                f"{_fmt_opt(stack_ck.get('limit'), 'B', '≤ ')} | "
                f"{_status_badge(stack_ck.get('ok'))} |"
            )

    if evaluation:
        feat_cyc = lat.get("feat_cyc_avg")
        inf_cyc = lat.get("inf_cyc_avg")
        feat_ck = eval_checks.get("feat_cyc_regression", {})
        inf_ck = eval_checks.get("inf_cyc_regression", {})
        lines.append(
            f"| 特征提取平均周期（≈{lat.get('feat_us_avg', 0):.1f} µs） | {_fmt_opt(feat_cyc, 'cyc')} | "
            f"{_fmt_opt(base.get('feat_cyc_avg'), 'cyc')} | "
            f"{fmt_delta(feat_cyc, base.get('feat_cyc_avg'), 'cyc')} | "
            f"{_fmt_opt(feat_ck.get('limit'), 'cyc', '≤ ')} | "
            f"{_status_badge(feat_ck.get('ok'))} |"
        )
        lines.append(
            f"| INT8 推理平均周期（≈{lat.get('inf_us_avg', 0):.1f} µs） | {_fmt_opt(inf_cyc, 'cyc')} | "
            f"{_fmt_opt(base.get('inf_cyc_avg'), 'cyc')} | "
            f"{fmt_delta(inf_cyc, base.get('inf_cyc_avg'), 'cyc')} | "
            f"{_fmt_opt(inf_ck.get('limit'), 'cyc', '≤ ')} | "
            f"{_status_badge(inf_ck.get('ok'))} |"
        )
        q_ck = eval_checks.get("max_q_out_diff", {})
        lines.append(
            f"| Golden `q_out` 最大偏差（完全一致率 {golden.get('q_out_exact_rate', 0)*100:.2f}%） | "
            f"{golden.get('max_q_out_diff', '—')} LSB | 0 LSB | — | "
            f"≤ {q_ck.get('limit', 1)} LSB | {_status_badge(q_ck.get('ok'))} |"
        )
    lines.append("")

    # 2. 分场景检测表现
    if evaluation and evaluation.get("by_scenario"):
        lines.extend([
            "### 分场景检测表现（0–2 hp 训练 / 未见 3 hp + 多档 SNR）",
            "",
            "| 场景 | 负载 | SNR | N | ROC-AUC | F1 | Precision | Recall | FPR | Max LSB | 状态 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for sc in evaluation["by_scenario"]:
            snr_s = "clean" if sc.get("snr_db") is None else f"{sc['snr_db']} dB"
            lines.append(
                f"| `{sc['name']}` | {sc.get('domain', '—')} | {snr_s} | {sc['n']} | "
                f"{sc['auc']:.4f} | {sc['f1']:.4f} | {sc['precision']:.4f} | {sc['recall']:.4f} | "
                f"{sc['fpr']:.4f} | {sc['max_q_out_diff']} | {_status_badge(sc.get('passed'))} |"
            )
        det = evaluation["detection"]
        lines.append(
            f"| **总计** | 全部 | — | **{det['n']}** | **{det['auc']:.4f}** | **{det['f1']:.4f}** | "
            f"**{det['precision']:.4f}** | **{det['recall']:.4f}** | **{det['fpr']:.4f}** | "
            f"**{golden.get('max_q_out_diff', '—')}** | {_status_badge(evaluation.get('passed'))} |"
        )
        lines.append("")

    # 3. 端到端 MQTT 与流式链路状态
    if e2e_mqtt is not None or e2e_stream is not None:
        lines.extend(["### 端到端链路（Renode ↔ Bridge ↔ Mosquitto）", ""])
        if e2e_mqtt is not None:
            lines.append(
                f"- **自测上行**（设备 `{e2e_mqtt.get('device')}`）：boot={e2e_mqtt.get('boot_received')}，"
                f"summary={e2e_mqtt.get('summary_received')}，"
                f"推理消息 **{e2e_mqtt.get('inference_received')} / {e2e_mqtt.get('inference_expected')}** "
                f"→ {_status_badge(e2e_mqtt.get('passed'))}"
            )
        if e2e_stream is not None:
            extra_parts = []
            if "snr_lut_ok" in e2e_stream or "asset_cal_ok" in e2e_stream:
                extra_parts.append(f"SNR LUT 切换={e2e_stream.get('snr_lut_ok')}")
                extra_parts.append(f"按设备在线校准={e2e_stream.get('asset_cal_ok')}")
            if "timeout_recovered" in e2e_stream:
                extra_parts.append(f"断帧超时自愈={e2e_stream.get('timeout_recovered')}")
            if "debounce_ok" in e2e_stream:
                extra_parts.append(f"M-of-K 防抖={e2e_stream.get('debounce_ok')}")
            if "set_cal_ok" in e2e_stream:
                extra_parts.append(f"SET_CAL 恢复={e2e_stream.get('set_cal_ok')}")
            if "flash_persist_ok" in e2e_stream:
                extra_parts.append(f"Flash 持久化={e2e_stream.get('flash_persist_ok')}")
            if "burst_rx_ok" in e2e_stream:
                extra_parts.append(
                    f"中断突发={e2e_stream.get('burst_rx_ok')} (rx_ovr={e2e_stream.get('rx_overruns', 0)})"
                )
            extra_s = ("，" + "，".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"- **UART RX 双向流式**（设备 `{e2e_stream.get('device')}`）："
                f"CRC 错帧拦截={e2e_stream.get('crc_error_rejected')}，"
                f"流式回包 **{e2e_stream.get('stream_received')} / {e2e_stream.get('stream_sent')}**，"
                f"最大偏差 **{e2e_stream.get('max_q_out_diff')} LSB**{extra_s} "
                f"→ {_status_badge(e2e_stream.get('passed'))}"
            )
        lines.append("")

    lines.append("> 注：Renode 为功能级仿真，周期数用于相对基线的回归监控，按 168 MHz 换算微秒仅供参考。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resources", type=pathlib.Path)
    ap.add_argument("--eval", dest="evaluation", type=pathlib.Path)
    ap.add_argument("--baseline", type=pathlib.Path)
    ap.add_argument("--e2e-mqtt", type=pathlib.Path)
    ap.add_argument("--e2e-stream", type=pathlib.Path)
    ap.add_argument("--commit")
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    md = render_report(
        resources=_load(args.resources),
        evaluation=_load(args.evaluation),
        baseline=_load(args.baseline),
        e2e_mqtt=_load(args.e2e_mqtt),
        e2e_stream=_load(args.e2e_stream),
        commit=args.commit,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
