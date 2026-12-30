#!/usr/bin/env python3
"""评估虚拟 MCU 串口输出：golden 一致性、分场景检测效果（跨负载/多档 SNR）与周期回归。

仅使用 Python 标准库，便于在 CI 轻量化环境中直接运行。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys


def roc_auc(labels: list[int], scores: list[float]) -> float:
    """使用秩和（Mann-Whitney U，含并列平均秩）计算 ROC-AUC。"""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def percentile(vals: list[float] | list[int], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def summarize_group(labels: list[int], scores: list[float], preds: list[bool]) -> dict:
    tp = fp = tn = fn = 0
    norm_s: list[float] = []
    fault_s: list[float] = []
    for y, sc, pred in zip(labels, scores, preds):
        if y == 1:
            fault_s.append(sc)
            if pred:
                tp += 1
            else:
                fn += 1
        else:
            norm_s.append(sc)
            if pred:
                fp += 1
            else:
                tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    auc = roc_auc(labels, scores) if labels else 0.0
    return {
        "n": len(labels),
        "f1": f1,
        "auc": auc,
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "norm_p50": percentile(norm_s, 0.50),
        "fault_p05": percentile(fault_s, 0.05),
    }


def parse_uart(path: pathlib.Path):
    boot = None
    summary = None
    rows: dict[int, dict] = {}
    invalid = 0
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip("\r\n\x00 ")
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not isinstance(obj, dict):
            invalid += 1
            continue
        if obj.get("boot") is True:
            boot = obj
        elif obj.get("done") is True:
            summary = obj
        elif obj.get("stream_ready") is True:
            continue
        elif obj.get("ctrl_ack") is True or obj.get("cal_done") is True:
            continue
        elif obj.get("stream") is True:
            continue
        elif "seq" in obj:
            rows[int(obj["seq"])] = obj
        else:
            invalid += 1
    return boot, rows, summary, invalid


def render_markdown(report: dict, resources: dict | None) -> str:
    lines = ["## VirtEdge-CI 虚拟 HIL 验证报告", ""]
    status = "PASS" if report["passed"] and (resources is None or resources.get("passed", True)) else "FAIL"
    lines.append(f"**总体结果：{status}**")
    lines.append("")

    if resources:
        lines.extend([
            "### 资源占用（STM32F407VG：1 MB Flash / 128 KB SRAM1+2）",
            "",
            "| 指标 | 数值 | 门限 | 状态 |",
            "|---|---:|---:|:---:|",
        ])
        by_name = {c["name"]: c for c in resources["checks"]}

        def row(label, val_s, key):
            c = by_name.get(key)
            if c is None:
                return f"| {label} | {val_s} | — | — |"
            return f"| {label} | {val_s} | ≤ {c['limit']:,} B | {'PASS' if c['ok'] else 'FAIL'} |"

        flash_tot = resources.get("flash_total_bytes", resources["sections"]["flash_total"])
        lines.append(row("固件本体 Flash（含模型，不含测试向量）", f"{resources['flash_firmware_bytes']:,} B", "flash_firmware_bytes"))
        lines.append(row("INT8 模型大小", f"{resources['model_bytes']:,} B", ""))
        lines.append(row("内置测试向量 Flash", f"{resources['test_vectors_bytes']:,} B", ""))
        lines.append(row("总 Flash（text+data）", f"{flash_tot:,} B", "flash_total_bytes"))
        lines.append(row("总 RAM（data+bss）", f"{resources['ram_total_bytes']:,} B", "ram_total_bytes"))
        if resources.get("arena_used_bytes") is not None:
            lines.append(row("TFLM Arena 实占", f"{resources['arena_used_bytes']:,} / {resources['arena_size_bytes']:,} B", "arena_used_bytes"))
        lines.append("")

    g = report["golden_alignment"]
    m = report["detection"]
    lat = report["latency"]
    cpu_mhz = report["boot"]["cpu_hz"] / 1e6 if report.get("boot") and report["boot"].get("cpu_hz") else 168.0
    checks = {c["name"]: c for c in report["checks"]}

    def ck(name):
        c = checks.get(name)
        return ("PASS" if c["ok"] else "FAIL") if c else "—"

    lines.extend([
        "### 总体检测效果与 Golden 对齐",
        "",
        "| 指标 | 数值 | 门限 | 状态 |",
        "|---|---:|---:|:---:|",
        f"| 样本数（完成 / 期望） | {report['n_received']} / {report['n_expected']} | 全部完成 | {ck('complete_count')} |",
        f"| `q_out` 最大绝对误差 | {g['max_q_out_diff']} LSB | ≤ {checks['max_q_out_diff']['limit']} LSB | {ck('max_q_out_diff')} |",
        f"| `q_out` 完全一致率 | {g['q_out_exact_rate']*100:.2f}% | — | — |",
        f"| Score 最大绝对误差 | {g['max_score_diff']:.6f} | — | — |",
        f"| 异常判定一致率 | {g['decision_match_rate']*100:.2f}% | — | — |",
        f"| 总体 F1（含极低 SNR 压力场景） | {m['f1']:.4f} | ≥ {checks['f1']['limit']:.2f} | {ck('f1')} |",
        f"| 总体 ROC-AUC | {m['auc']:.4f} | ≥ {checks['auc']['limit']:.2f} | {ck('auc')} |",
        f"| Precision / Recall / FPR | {m['precision']:.4f} / {m['recall']:.4f} / {m['fpr']:.4f} | — | — |",
        f"| 混淆矩阵 (TP/FP/TN/FN) | {m['tp']} / {m['fp']} / {m['tn']} / {m['fn']} | — | — |",
        "",
    ])

    if report.get("by_scenario"):
        lines.extend([
            "### 分场景评估（0–2 hp 训练 / 未见 3 hp 跨负载 + 多档 SNR 环境底噪）",
            "",
            "| 场景 | 负载 | SNR | N | ROC-AUC | F1 | Precision | Recall | FPR | Max LSB | 门限 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for sc in report["by_scenario"]:
            snr_s = "clean" if sc.get("snr_db") is None else f"{sc['snr_db']} dB"
            gate_ok = sc.get("passed", True)
            lines.append(
                f"| `{sc['name']}` | {sc.get('domain', '—')} | {snr_s} | {sc['n']} | "
                f"{sc['auc']:.4f} | {sc['f1']:.4f} | {sc['precision']:.4f} | {sc['recall']:.4f} | "
                f"{sc['fpr']:.4f} | {sc['max_q_out_diff']} | {'PASS' if gate_ok else 'FAIL'} |"
            )
        lines.append("")

    lines.extend([
        f"### 仿真周期与估算延迟（时钟源：`{report['boot'].get('clk', '?')}`，按 {cpu_mhz:.0f} MHz 估算）",
        "",
        "> 注：Renode 为功能级仿真，非周期精确模型；周期数用于版本间回归对比，换算微秒仅供参考。",
        "",
        "| 阶段 | 平均周期 | P95 周期 | 最大周期 | 估算平均耗时 | 回归检查 |",
        "|---|---:|---:|---:|---:|:---:|",
        f"| 特征提取（CMSIS-DSP RFFT） | {lat['feat_cyc_avg']:,.0f} | {lat['feat_cyc_p95']:,.0f} | {lat['feat_cyc_max']:,} | {lat['feat_us_avg']:.1f} µs | {ck('feat_cyc_regression')} |",
        f"| INT8 推理（TFLM + CMSIS-NN） | {lat['inf_cyc_avg']:,.0f} | {lat['inf_cyc_p95']:,.0f} | {lat['inf_cyc_max']:,} | {lat['inf_us_avg']:.1f} µs | {ck('inf_cyc_regression')} |",
        f"| 合计（单窗 1024 点 ≈ 85.3 ms） | {lat['total_cyc_avg']:,.0f} | {lat['total_cyc_p95']:,.0f} | {lat['total_cyc_max']:,} | {lat['total_us_avg']:.1f} µs | — |",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uart-log", type=pathlib.Path, required=True)
    ap.add_argument("--golden", type=pathlib.Path, required=True)
    ap.add_argument("--baseline", type=pathlib.Path)
    ap.add_argument("--resources", type=pathlib.Path, help="可选：check_resources.py 输出 JSON，用于合并 Markdown 摘要")
    ap.add_argument("--max-q-diff", type=int, default=1)
    ap.add_argument("--min-f1", type=float, default=0.85, help="全场景总体 F1 门限")
    ap.add_argument("--min-auc", type=float, default=0.95, help="全场景总体 ROC-AUC 门限")
    ap.add_argument("--max-cyc-regression", type=float, default=0.10, help="相对基线允许的最大周期增长比例")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--markdown", type=pathlib.Path)
    args = ap.parse_args()

    golden_doc = json.loads(args.golden.read_text(encoding="utf-8"))
    golden = golden_doc["vectors"]
    scenario_specs = {sc["id"]: sc for sc in golden_doc.get("scenarios", [])}
    boot, rows, summary, invalid = parse_uart(args.uart_log)

    n_expected = len(golden)
    missing = [g["seq"] for g in golden if g["seq"] not in rows]

    max_q_diff = 0
    q_total = 0
    q_exact = 0
    max_score_diff = 0.0
    max_thr_diff = 0.0
    max_snr_diff = 0.0
    thr_checked = 0
    dec_matches = 0
    sc_mismatch = 0

    labels: list[int] = []
    scores: list[float] = []
    preds: list[bool] = []
    feat_cycs: list[int] = []
    inf_cycs: list[int] = []
    tot_cycs: list[int] = []

    by_sc_raw: dict[int, dict] = {}

    for g in golden:
        seq = g["seq"]
        if seq not in rows:
            continue
        r = rows[seq]
        gq, rq = g["q_out"], r["q_out"]
        vec_q_diff = 0
        for a, b in zip(gq, rq):
            d = abs(int(a) - int(b))
            if d > vec_q_diff:
                vec_q_diff = d
            if d > max_q_diff:
                max_q_diff = d
            if d == 0:
                q_exact += 1
            q_total += 1
        sd = abs(float(r["score"]) - float(g["score"]))
        if sd > max_score_diff:
            max_score_diff = sd
        if "threshold" in g and "thr" in r:
            td = abs(float(r["thr"]) - float(g["threshold"]))
            if td > max_thr_diff:
                max_thr_diff = td
            thr_checked += 1
        if "snr_db" in g and "snr" in r:
            snd = abs(float(r["snr"]) - float(g["snr_db"]))
            if snd > max_snr_diff:
                max_snr_diff = snd
        if bool(r["anomaly"]) == bool(g["anomaly"]):
            dec_matches += 1

        y = int(g["label"])
        sc_val = float(r["score"])
        pred = bool(r["anomaly"])
        labels.append(y)
        scores.append(sc_val)
        preds.append(pred)

        if "scenario_id" in g:
            sc_id = int(g["scenario_id"])
            if "sc" in r and int(r["sc"]) != sc_id:
                sc_mismatch += 1
            bucket = by_sc_raw.setdefault(sc_id, {"labels": [], "scores": [], "preds": [], "max_q_diff": 0})
            bucket["labels"].append(y)
            bucket["scores"].append(sc_val)
            bucket["preds"].append(pred)
            bucket["max_q_diff"] = max(bucket["max_q_diff"], vec_q_diff)

        fc, ic = int(r["feat_cyc"]), int(r["inf_cyc"])
        feat_cycs.append(fc)
        inf_cycs.append(ic)
        tot_cycs.append(fc + ic)

    det = summarize_group(labels, scores, preds)

    cpu_hz = int(boot["cpu_hz"]) if boot and boot.get("cpu_hz") else 168_000_000
    feat_avg = statistics.fmean(feat_cycs) if feat_cycs else 0.0
    inf_avg = statistics.fmean(inf_cycs) if inf_cycs else 0.0
    tot_avg = statistics.fmean(tot_cycs) if tot_cycs else 0.0

    checks = [
        {"name": "boot_ok", "ok": bool(boot and boot.get("rc") == [0, 0])},
        {"name": "summary_ok", "ok": bool(summary and summary.get("done") is True and summary.get("errors", 1) == 0)},
        {"name": "complete_count", "value": len(rows), "limit": n_expected, "ok": len(missing) == 0 and len(rows) == n_expected},
        {"name": "no_invalid_lines", "value": invalid, "limit": 0, "ok": invalid == 0},
        {"name": "scenario_id_match", "value": sc_mismatch, "limit": 0, "ok": sc_mismatch == 0},
        {"name": "max_q_out_diff", "value": max_q_diff, "limit": args.max_q_diff, "ok": max_q_diff <= args.max_q_diff},
        {"name": "f1", "value": det["f1"], "limit": args.min_f1, "ok": det["f1"] >= args.min_f1},
        {"name": "auc", "value": det["auc"], "limit": args.min_auc, "ok": det["auc"] >= args.min_auc},
    ]
    if thr_checked > 0:
        checks.append({"name": "max_thr_diff", "value": round(max_thr_diff, 6), "limit": 1e-3, "ok": max_thr_diff <= 1e-3})

    by_scenario = []
    for sc_id in sorted(by_sc_raw.keys()):
        spec = scenario_specs.get(sc_id, {"id": sc_id, "name": f"scenario_{sc_id}"})
        b = by_sc_raw[sc_id]
        sm = summarize_group(b["labels"], b["scores"], b["preds"])
        sc_ok = True
        if spec.get("min_f1") is not None:
            ok_f1 = sm["f1"] >= float(spec["min_f1"])
            checks.append({"name": f"sc:{spec['name']}:f1", "value": round(sm["f1"], 4), "limit": spec["min_f1"], "ok": ok_f1})
            sc_ok = sc_ok and ok_f1
        if spec.get("min_auc") is not None:
            ok_auc = sm["auc"] >= float(spec["min_auc"])
            checks.append({"name": f"sc:{spec['name']}:auc", "value": round(sm["auc"], 4), "limit": spec["min_auc"], "ok": ok_auc})
            sc_ok = sc_ok and ok_auc
        by_scenario.append({
            "id": sc_id,
            "name": spec["name"],
            "domain": spec.get("domain"),
            "snr_db": spec.get("snr_db"),
            "max_q_out_diff": b["max_q_diff"],
            "passed": sc_ok and b["max_q_diff"] <= args.max_q_diff,
            **sm,
        })

    baseline_info = None
    if args.baseline and args.baseline.exists():
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline_info = base
        for key, val in [("inf_cyc_avg", inf_avg), ("feat_cyc_avg", feat_avg)]:
            if key in base and base[key] > 0:
                lim = base[key] * (1.0 + args.max_cyc_regression)
                checks.append({
                    "name": key.replace("_avg", "_regression"),
                    "value": round(val, 1),
                    "baseline": base[key],
                    "limit": round(lim, 1),
                    "ok": val <= lim,
                })

    report = {
        "boot": boot,
        "summary": summary,
        "n_expected": n_expected,
        "n_received": len(rows),
        "missing": missing,
        "invalid_lines": invalid,
        "golden_alignment": {
            "max_q_out_diff": max_q_diff,
            "q_out_exact_rate": q_exact / q_total if q_total else 0.0,
            "max_score_diff": max_score_diff,
            "max_thr_diff": max_thr_diff,
            "max_snr_diff": max_snr_diff,
            "decision_match_rate": dec_matches / len(rows) if rows else 0.0,
        },
        "detection": det,
        "by_scenario": by_scenario,
        "latency": {
            "cpu_hz": cpu_hz,
            "feat_cyc_avg": feat_avg,
            "feat_cyc_p95": percentile(feat_cycs, 0.95),
            "feat_cyc_max": max(feat_cycs) if feat_cycs else 0,
            "feat_us_avg": feat_avg * 1e6 / cpu_hz,
            "inf_cyc_avg": inf_avg,
            "inf_cyc_p95": percentile(inf_cycs, 0.95),
            "inf_cyc_max": max(inf_cycs) if inf_cycs else 0,
            "inf_us_avg": inf_avg * 1e6 / cpu_hz,
            "total_cyc_avg": tot_avg,
            "total_cyc_p95": percentile(tot_cycs, 0.95),
            "total_cyc_max": max(tot_cycs) if tot_cycs else 0,
            "total_us_avg": tot_avg * 1e6 / cpu_hz,
            "note": "estimated from Renode functional simulation; use for regression tracking",
        },
        "baseline": baseline_info,
        "checks": checks,
        "passed": all(c["ok"] for c in checks),
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        res_doc = json.loads(args.resources.read_text(encoding="utf-8")) if args.resources and args.resources.exists() else None
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report, res_doc), encoding="utf-8")

    print(json.dumps({k: report[k] for k in ("n_received", "n_expected", "invalid_lines",
                                              "golden_alignment", "detection", "by_scenario",
                                              "latency", "checks", "passed")},
                     indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
