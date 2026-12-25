"""tools/render_report.py 单元测试：基线 Δ 格式化、完整渲染与失败高亮。"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import render_report  # noqa: E402


def test_fmt_delta():
    assert render_report.fmt_delta(62572, 61548, "B") == "+1,024 B (+1.66%)"
    assert render_report.fmt_delta(18110, 18610, "cyc") == "-500 cyc (-2.69%)"
    assert render_report.fmt_delta(25760, 25760, "B") == "+0 B (+0.00%)"
    assert render_report.fmt_delta(None, 100, "B") == "—"


def test_render_report_pass_and_marker():
    resources = {
        "flash_firmware_bytes": 62548,
        "ram_total_bytes": 25760,
        "arena_used_bytes": 2260,
        "arena_size_bytes": 4096,
        "checks": [
            {"name": "flash_firmware_bytes", "value": 62548, "limit": 262144, "ok": True},
            {"name": "ram_total_bytes", "value": 25760, "limit": 65536, "ok": True},
            {"name": "arena_used_bytes", "value": 2260, "limit": 8192, "ok": True},
        ],
        "passed": True,
    }
    evaluation = {
        "boot": {"clk": "systick", "cpu_hz": 168_000_000},
        "golden_alignment": {"max_q_out_diff": 0, "q_out_exact_rate": 1.0},
        "latency": {"feat_cyc_avg": 80648, "feat_us_avg": 480.0, "inf_cyc_avg": 18610, "inf_us_avg": 110.8},
        "detection": {"n": 60, "auc": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "fpr": 0.0},
        "by_scenario": [{
            "name": "cross_load_3hp_clean", "domain": "3hp", "snr_db": None,
            "n": 60, "auc": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "fpr": 0.0,
            "max_q_out_diff": 0, "passed": True,
        }],
        "checks": [
            {"name": "max_q_out_diff", "value": 0, "limit": 1, "ok": True},
            {"name": "feat_cyc_regression", "value": 80648, "limit": 88712.8, "ok": True},
            {"name": "inf_cyc_regression", "value": 18610, "limit": 20471.0, "ok": True},
        ],
        "passed": True,
    }
    baseline = {"flash_firmware_bytes": 61548, "ram_total_bytes": 25760, "arena_used_bytes": 2260,
                "feat_cyc_avg": 80648, "inf_cyc_avg": 18610}
    e2e = {"device": "ci-test", "boot_received": True, "summary_received": True,
           "inference_received": 300, "inference_expected": 300, "passed": True}
    e2e_stream = {"device": "ci-test", "crc_error_rejected": True, "stream_sent": 10,
                  "stream_received": 10, "decision_matched": 10, "max_q_out_diff": 0, "passed": True}

    md = render_report.render_report(resources, evaluation, baseline, e2e, e2e_stream, commit="abcdef1234567")
    assert md.startswith(render_report.COMMENT_MARKER)
    assert "**总体结果：PASS**" in md
    assert "提交：`abcdef1`" in md
    assert "+1,000 B (+1.62%)" in md
    assert "300 / 300" in md
    assert "10 / 10" in md
    assert "CRC 错帧拦截=True" in md
    assert "### 失败门禁" not in md


def test_render_report_highlights_failures_and_handles_missing_e2e():
    resources = {
        "flash_firmware_bytes": 300000,
        "ram_total_bytes": 70000,
        "checks": [
            {"name": "flash_firmware_bytes", "value": 300000, "limit": 262144, "ok": False},
            {"name": "ram_total_bytes", "value": 70000, "limit": 65536, "ok": False},
        ],
        "passed": False,
    }
    md = render_report.render_report(resources, None, {"flash_firmware_bytes": 61548}, None)
    assert "**总体结果：FAIL**" in md
    assert "### 失败门禁" in md
    assert "`resources.flash_firmware_bytes`" in md
    assert "`resources.ram_total_bytes`" in md
    assert "**FAIL**" in md
