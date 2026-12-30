"""host/bridge.py 单元测试：JSON 校验、Telnet 协商与 TCP 分包按行解析。"""
from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
import bridge  # noqa: E402


def test_classify_valid_messages():
    assert bridge.classify({
        "boot": True, "fw": "494068d", "n": 300,
        "threshold": 3.0958, "clk": "systick", "cpu_hz": 168_000_000,
    }) == "boot"
    assert bridge.classify({
        "seq": 0, "sc": 1, "label": 0, "score": 0.42, "anomaly": False,
        "feat_cyc": 80648, "inf_cyc": 18610, "q_out": [-1, 0, 1],
    }) == "inference"
    assert bridge.classify({
        "done": True, "n": 300, "errors": 0,
        "tp": 150, "fp": 1, "tn": 149, "fn": 0, "inf_cyc_avg": 18610,
    }) == "summary"
    assert bridge.classify({"done": True, "error": "init"}) == "summary"


@pytest.mark.parametrize("bad_msg", [
    {},
    {"unknown": 1},
    {"boot": True, "fw": "dev"},  # 缺字段
    {"seq": True, "label": 0, "score": 0.1, "anomaly": False, "feat_cyc": 1, "inf_cyc": 1, "q_out": []},  # bool 不是合法 int
    {"seq": 0, "label": 0, "score": "0.1", "anomaly": False, "feat_cyc": 1, "inf_cyc": 1, "q_out": []},   # score 类型错误
    {"seq": 0, "label": 0, "score": 0.1, "anomaly": 0, "feat_cyc": 1, "inf_cyc": 1, "q_out": []},         # anomaly 非 bool
    {"done": True, "n": 300},  # 缺 tp/fp/tn/fn/inf_cyc_avg
])
def test_classify_rejects_malformed_messages(bad_msg):
    assert bridge.classify(bad_msg) is None


def test_telnet_iac_reply():
    # Renode 实际发出的协商序列：IAC DO BINARY, IAC WILL ECHO, IAC WILL SGA, IAC WONT LINEMODE
    renode_hello = b'\xff\xfd\x00\xff\xfb\x01\xff\xfb\x03\xff\xfc"'
    reply = bridge._telnet_reply(renode_hello)
    # 期望：DO(fd)->WILL(fb), WILL(fb)->DO(fd), WONT(fc) 忽略
    assert reply == b"\xff\xfb\x00\xff\xfd\x01\xff\xfd\x03"
    assert bridge._telnet_reply(b"plain ascii prompt (virtedge) ") == b""


def test_lines_reassembles_fragmented_tcp_chunks():
    class FakeSock:
        def __init__(self, chunks):
            self._chunks = list(chunks)

        def recv(self, _n):
            return self._chunks.pop(0) if self._chunks else b""

    sock = FakeSock([b'{"a":', b'1}\r\n{"b":2}\n{"c":', b"3}"])
    assert list(bridge.lines(sock)) == [b'{"a":1}\r', b'{"b":2}', b'{"c":3}']


def test_dashboard_uses_offline_vendored_assets():
    dash = ROOT / "host" / "dashboard"
    html = (dash / "index.html").read_text(encoding="utf-8")
    assert "cdn.jsdelivr.net" not in html
    assert 'src="vendor/mqtt.min.js"' in html
    assert 'src="vendor/chart.umd.min.js"' in html
    assert (dash / "vendor" / "mqtt.min.js").stat().st_size > 100_000
    assert (dash / "vendor" / "chart.umd.min.js").stat().st_size > 100_000
    assert '"3hp -6dB"' in html
