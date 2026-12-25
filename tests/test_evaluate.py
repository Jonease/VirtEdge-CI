"""tools/evaluate.py 正向与负向门禁测试。

通过构造精准的合成串口日志与 golden 数据，验证每一个 CI 质量门禁在回归时确实返回非零退出码。
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVAL_SCRIPT = ROOT / "tools" / "evaluate.py"
sys.path.insert(0, str(ROOT / "tools"))
import evaluate  # noqa: E402


def _make_fixture(tmp_path: pathlib.Path, *,
                  q_offset_on_seq0: int = 0,
                  inf_cyc: int = 18610,
                  feat_cyc: int = 80648,
                  flip_sc1_anomalies: bool = False,
                  drop_last: bool = False,
                  inject_garbage: bool = False,
                  boot_rc: list[int] | None = None,
                  summary_errors: int = 0,
                  wrong_sc_on_seq0: bool = False):
    scenarios = [
        {"id": 0, "name": "in_domain_clean", "domain": "0-2hp", "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
        {"id": 1, "name": "cross_load_3hp_clean", "domain": "3hp", "snr_db": None, "min_f1": 0.95, "min_auc": 0.98},
    ]
    thr = 3.0
    vectors = []
    uart_lines = [
        json.dumps({
            "boot": True, "fw": "test", "n": 20, "threshold": thr,
            "clk": "systick", "cpu_hz": 168_000_000,
            "arena_used": 2260, "arena_size": 4096,
            "rc": boot_rc if boot_rc is not None else [0, 0],
        })
    ]
    seq = 0
    for sc in scenarios:
        for label in (0, 1):
            for _ in range(5):
                score = 0.5 if label == 0 else 10.0
                q_out = [10, -5, 3, 0]
                vectors.append({
                    "seq": seq,
                    "scenario_id": sc["id"],
                    "scenario": sc["name"],
                    "label": label,
                    "q_out": q_out,
                    "score": score,
                    "anomaly": score > thr,
                })

                mcu_q = list(q_out)
                if seq == 0 and q_offset_on_seq0:
                    mcu_q[0] += q_offset_on_seq0
                mcu_score = score
                mcu_anom = score > thr
                if flip_sc1_anomalies and sc["id"] == 1:
                    # 翻转场景 1 判定（令其 F1=0、AUC 跌落），测试分场景门禁拦截
                    mcu_score = 10.0 if label == 0 else 0.5
                    mcu_anom = not mcu_anom
                mcu_sc = (sc["id"] + 1) if (seq == 0 and wrong_sc_on_seq0) else sc["id"]

                if not (drop_last and seq == 19):
                    uart_lines.append(json.dumps({
                        "seq": seq, "sc": mcu_sc, "label": label,
                        "score": mcu_score, "anomaly": mcu_anom,
                        "feat_cyc": feat_cyc, "inf_cyc": inf_cyc, "q_out": mcu_q,
                    }))
                seq += 1

    if inject_garbage:
        uart_lines.append("CORRUPTED_NON_JSON_UART_LINE")
    uart_lines.append(json.dumps({
        "done": True, "n": 19 if drop_last else 20, "errors": summary_errors,
        "tp": 10, "fp": 0, "tn": 10, "fn": 0,
        "feat_cyc_avg": feat_cyc, "feat_cyc_max": feat_cyc,
        "inf_cyc_avg": inf_cyc, "inf_cyc_max": inf_cyc,
    }))

    golden_p = tmp_path / "golden.json"
    uart_p = tmp_path / "uart.jsonl"
    base_p = tmp_path / "baseline.json"
    out_p = tmp_path / "eval.json"
    golden_p.write_text(json.dumps({"threshold": thr, "scenarios": scenarios, "vectors": vectors}), encoding="utf-8")
    uart_p.write_text("\n".join(uart_lines) + "\n", encoding="utf-8")
    base_p.write_text(json.dumps({"feat_cyc_avg": 80648, "inf_cyc_avg": 18610}), encoding="utf-8")
    return golden_p, uart_p, base_p, out_p


def _run_eval(golden_p, uart_p, base_p, out_p, extra=()):
    proc = subprocess.run(
        [sys.executable, str(EVAL_SCRIPT),
         "--uart-log", str(uart_p), "--golden", str(golden_p),
         "--baseline", str(base_p), "--out", str(out_p), *extra],
        capture_output=True, text=True,
    )
    report = json.loads(out_p.read_text(encoding="utf-8"))
    checks = {c["name"]: c for c in report["checks"]}
    return proc.returncode, report, checks


def test_happy_path_passes(tmp_path):
    g, u, b, o = _make_fixture(tmp_path)
    rc, rep, checks = _run_eval(g, u, b, o)
    assert rc == 0
    assert rep["passed"] is True
    assert rep["golden_alignment"]["max_q_out_diff"] == 0
    assert len(rep["by_scenario"]) == 2
    assert all(c["ok"] for c in checks.values())


def test_negative_q_out_drift_fails(tmp_path):
    g, u, b, o = _make_fixture(tmp_path, q_offset_on_seq0=2)
    rc, rep, checks = _run_eval(g, u, b, o)
    assert rc == 1
    assert rep["passed"] is False
    assert checks["max_q_out_diff"]["ok"] is False
    assert checks["max_q_out_diff"]["value"] == 2


def test_negative_inf_cycle_regression_fails(tmp_path):
    # +15% 超过默认 +10% 门限
    g, u, b, o = _make_fixture(tmp_path, inf_cyc=int(18610 * 1.15))
    rc, rep, checks = _run_eval(g, u, b, o)
    assert rc == 1
    assert checks["inf_cyc_regression"]["ok"] is False
    assert checks["feat_cyc_regression"]["ok"] is True


def test_negative_feat_cycle_regression_fails(tmp_path):
    g, u, b, o = _make_fixture(tmp_path, feat_cyc=int(80648 * 1.15))
    rc, rep, checks = _run_eval(g, u, b, o)
    assert rc == 1
    assert checks["feat_cyc_regression"]["ok"] is False
    assert checks["inf_cyc_regression"]["ok"] is True


def test_negative_scenario_f1_drop_fails(tmp_path):
    g, u, b, o = _make_fixture(tmp_path, flip_sc1_anomalies=True)
    rc, rep, checks = _run_eval(g, u, b, o, extra=("--min-f1", "0.40", "--min-auc", "0.40"))
    assert rc == 1
    assert checks["sc:in_domain_clean:f1"]["ok"] is True
    assert checks["sc:cross_load_3hp_clean:f1"]["ok"] is False
    assert checks["sc:cross_load_3hp_clean:auc"]["ok"] is False


@pytest.mark.parametrize("kwargs,failed_check", [
    ({"drop_last": True}, "complete_count"),
    ({"inject_garbage": True}, "no_invalid_lines"),
    ({"boot_rc": [0, -3]}, "boot_ok"),
    ({"summary_errors": 2}, "summary_ok"),
    ({"wrong_sc_on_seq0": True}, "scenario_id_match"),
])
def test_negative_protocol_integrity_checks(tmp_path, kwargs, failed_check):
    g, u, b, o = _make_fixture(tmp_path, **kwargs)
    rc, rep, checks = _run_eval(g, u, b, o)
    assert rc == 1
    assert checks[failed_check]["ok"] is False


def test_roc_auc_edge_cases():
    assert evaluate.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert evaluate.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert evaluate.roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert evaluate.roc_auc([0, 1, 0, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(0.875)
