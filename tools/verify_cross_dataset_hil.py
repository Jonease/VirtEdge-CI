#!/usr/bin/env python3
"""在不改动仓库 firmware/model/ 的前提下，为指定数据集在临时目录构建 STM32F407VG 固件并跑通 Renode 虚拟 HIL。

用途：验证同一套未改动的 STM32F407VG 固件（CMSIS-DSP 1024 点 RFFT + TFLM + CMSIS-NN INT8）
在 UORED-VAFCLS / XJTU-SY 等新数据集跨轴承模型上依然实现 ≤ 1 LSB Golden 对齐与稳定的 Flash/RAM/周期表现，
同时规避将未查明开源许可证的数据集原始波形提交入公开仓库的风险。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_cmd(cmd: list[str], *, cwd: pathlib.Path = ROOT) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("uored", "xjtu"), required=True)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--work-dir", type=pathlib.Path, required=True)
    ap.add_argument("--renode-test", type=pathlib.Path, default=pathlib.Path("~/renode/renode-test").expanduser())
    ap.add_argument("--epochs", type=int, default=90)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--skip-build", action="store_true", help="复用已有 work-dir 内的训练与编译产物，仅重跑 Renode 与评估")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    work = args.work_dir.resolve()
    art_dir = work / "artifacts"
    fw_src = work / "firmware"
    fw_model = fw_src / "model"
    fw_build = fw_src / "build"
    robot_dir = work / "robot"
    uart_log = work / "uart_output.jsonl"

    if not args.skip_build:
        work.mkdir(parents=True, exist_ok=True)
        # 1. 导出该数据集的跨轴承 INT8 模型、Golden 与测试向量到临时目录
        run_cmd([
            sys.executable, str(ROOT / "training" / "train.py"),
            "--dataset", args.dataset,
            "--data", str(args.data),
            "--epochs", str(args.epochs),
            "--fold", str(args.fold),
            "--out-art", str(art_dir),
            "--out-fw", str(fw_model),
        ])

        # 2. 若固件源码骨架尚未就位，则复制并软链 third_party（支持增量重链接，省去重复编译 TFLM）
        if not (fw_src / "CMakeLists.txt").exists():
            for sub in ("cmake", "linker", "src", "CMakeLists.txt"):
                src = ROOT / "firmware" / sub
                dst = fw_src / sub
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                if src.is_dir():
                    shutil.copytree(src, dst)
                else:
                    shutil.copy2(src, dst)
            tp_dst = fw_src / "third_party"
            if not tp_dst.exists():
                tp_dst.symlink_to((ROOT / "firmware" / "third_party").resolve())
            run_cmd(["cmake", "-S", str(fw_src), "-B", str(fw_build)])

        # 3. 交叉编译 / 增量重链接 STM32F407VG ELF
        run_cmd(["cmake", "--build", str(fw_build), "-j"])
    elf_path = fw_build / "virtedge.elf"

    # 4. 在 Renode 1.15.3 上运行真实虚拟 MCU 推理
    robot_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([
        str(args.renode_test),
        "-r", str(robot_dir),
        "--variable", f"ELF:{elf_path}",
        "--variable", f"UART_LOG:{uart_log}",
        str(ROOT / "renode" / "virtedge.robot"),
    ])

    # 5. 资源占用与 Golden 对齐评估（跨轴承真实难例门限设 --min-f1 0.50 --min-auc 0.70，重点验证 0-1 LSB 与周期稳定性）
    res_json = work / "resources.json"
    eval_json = work / "eval.json"
    run_cmd([
        sys.executable, str(ROOT / "tools" / "check_resources.py"),
        "--elf", str(elf_path),
        "--uart-log", str(uart_log),
        "--out", str(res_json),
    ])
    proc = subprocess.run([
        sys.executable, str(ROOT / "tools" / "evaluate.py"),
        "--uart-log", str(uart_log),
        "--golden", str(art_dir / "golden.json"),
        "--baseline", str(ROOT / "tools" / "baseline.json"),
        "--resources", str(res_json),
        "--min-f1", "0.50",
        "--min-auc", "0.70",
        "--out", str(eval_json),
    ], cwd=ROOT)
    # 即使跨轴承某难例场景低于门限，也汇总完整实测报告（仅在 golden 对齐或资源失败时报错）
    resources = json.loads(res_json.read_text(encoding="utf-8"))
    evaluation = json.loads(eval_json.read_text(encoding="utf-8"))

    summary = {
        "dataset": args.dataset,
        "fold": args.fold,
        "eval_rc": proc.returncode,
        "resources": {
            "flash_firmware_bytes": resources["flash_firmware_bytes"],
            "model_bytes": resources["model_bytes"],
            "ram_total_bytes": resources["ram_total_bytes"],
            "arena_used_bytes": resources["arena_used_bytes"],
            "arena_size_bytes": resources["arena_size_bytes"],
            "passed": resources["passed"],
        },
        "golden_alignment": evaluation["golden_alignment"],
        "detection": evaluation["detection"],
        "by_scenario": evaluation["by_scenario"],
        "latency": evaluation["latency"],
        "n_received": evaluation["n_received"],
        "n_expected": evaluation["n_expected"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== [{args.dataset}] Cross-Dataset Renode HIL Summary -> {args.out} ===")
    print(json.dumps({
        "dataset": args.dataset,
        "flash_fw": summary["resources"]["flash_firmware_bytes"],
        "model_bytes": summary["resources"]["model_bytes"],
        "ram": summary["resources"]["ram_total_bytes"],
        "arena": summary["resources"]["arena_used_bytes"],
        "max_q_out_diff": summary["golden_alignment"]["max_q_out_diff"],
        "q_out_exact_rate": summary["golden_alignment"]["q_out_exact_rate"],
        "feat_cyc_avg": round(summary["latency"]["feat_cyc_avg"], 1),
        "inf_cyc_avg": round(summary["latency"]["inf_cyc_avg"], 1),
        "overall_auc": round(summary["detection"]["auc"], 4),
        "overall_f1": round(summary["detection"]["f1"], 4),
    }, indent=2))
    assert summary["resources"]["passed"], "Resource budget failed!"
    assert summary["golden_alignment"]["max_q_out_diff"] <= 1, "Golden alignment > 1 LSB!"
    return 0


if __name__ == "__main__":
    sys.exit(main())
