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
    for elem_id in ("hw-pill", "dev-list", "btn-flash-save", "btn-flash-erase", "btn-export-csv", "btn-export-json"):
        assert f'id="{elem_id}"' in html


def test_dashboard_server_multi_device_and_csv_export():
    """验证 dashboard_server 多设备自动发现与 CSV 遥测导出格式化。"""
    import types
    import dashboard_server

    store = dashboard_server.MqttStore("127.0.0.1", 1883)

    def feed(topic: str, payload: str):
        m = types.SimpleNamespace(topic=topic, payload=payload.encode("utf-8"))
        store._on_message(None, None, m)

    feed("virtedge/virtedge-01/status", "online")
    feed("virtedge/stm32-board-02/status", "online")
    feed(
        "virtedge/virtedge-01/inference",
        '{"seq":7,"sc":1,"label":0,"score":0.512,"thr":3.218,"snr":14.2,"bin":0,"mode":1,"cal":0,"anomaly":false,"feat_cyc":77305,"inf_cyc":16539,"stream":true,"ts":1700000000.5}',
    )

    snap = store.snapshot("virtedge-01", since=0)
    assert snap["known_devices"] == ["stm32-board-02", "virtedge-01"]
    assert len(snap["events"]) == 1

    csv_text = dashboard_server.format_events_csv(store.export_events("virtedge-01"))
    rows = csv_text.strip().splitlines()
    assert rows[0].startswith("seq,sc,label,score,thr,snr,")
    assert len(rows) == 2
    assert "7,1,0,0.512,3.218,14.2,0,1,0,false,77305,16539,true," in rows[1]


def test_serial_stream_pty_raw_binary_and_bridge_loop():
    """基于 Linux 伪终端 (pty) 实测 bridge.SerialStream 原始 8N1 二进制透传与桥接主循环。"""
    import json
    import os
    import pty
    import select
    import threading
    import protocol

    with pytest.raises(ValueError, match="unsupported baud"):
        bridge.SerialStream("/dev/null", baud=12345)

    master_fd, slave_fd = pty.openpty()
    slave_path = os.ttyname(slave_fd)
    try:
        # 1. 原始 8N1 二进制透传：含 Ctrl-C(0x03)、LF(0x0A)、CR(0x0D)、XON/XOFF(0x11/0x13)、0xFF 均不被转义
        raw_blob = protocol.pack_ctrl_frame(42, protocol.OP_FLASH_SAVE) + bytes([0x00, 0x03, 0x0A, 0x0D, 0x11, 0x13, 0x1A, 0xFF])
        ser = bridge.SerialStream(slave_path, baud=115200)
        try:
            ser.sendall(raw_blob)
            got = bytearray()
            while len(got) < len(raw_blob):
                r, _, _ = select.select([master_fd], [], [], 2.0)
                assert r, f"timed out reading PTY master, got {len(got)}/{len(raw_blob)}"
                got.extend(os.read(master_fd, 4096))
            assert bytes(got) == raw_blob
        finally:
            ser.close()

        # 2. 端到端桥接循环通过 --serial 路径读取 MCU JSON 行并在对端断开 (EIO) 时干净收尾
        class FakeInfo:
            def wait_for_publish(self, timeout=None):
                return None

        class FakeMqtt:
            def __init__(self):
                self.events = []

            def publish(self, topic, payload, qos=0, retain=False):
                self.events.append((topic, payload, retain))
                return FakeInfo()

        boot_line = json.dumps({
            "boot": True, "fw": "hw-test", "n": 0, "threshold": 3.2,
            "clk": "dwt", "cpu_hz": 168_000_000, "pll_168m": True, "persist_seq": 2,
        }) + "\r\n"
        inf_line = json.dumps({
            "seq": 10, "sc": 1, "label": 0, "score": 0.41, "anomaly": False,
            "feat_cyc": 77305, "inf_cyc": 16539, "stream": True, "q_out": [0, 1],
        }) + "\r\n"

        def mcu_writer():
            import time
            time.sleep(0.05)
            os.write(master_fd, (boot_line + inf_line).encode("utf-8"))
            time.sleep(0.05)
            os.close(master_fd)

        t = threading.Thread(target=mcu_writer, daemon=True)
        t.start()

        client = FakeMqtt()
        sock_lock = threading.Lock()
        uart_sock = [None]
        stats = {
            "boot": 0, "inference": 0, "summary": 0, "stream_ready": 0,
            "stream_error": 0, "ctrl_ack": 0, "cal_done": 0,
            "rx_frames": 0, "mcu_cmds": 0, "invalid": 0, "reconnects": 0,
        }
        rc = bridge.run_uart_bridge_loop(
            client=client,
            device="stm32-hw",
            uart_host="unused",
            uart_port=0,
            connect_timeout=2.0,
            auto_reconnect=False,
            reconnect_delay=0.05,
            exit_on_done=False,
            sock_lock=sock_lock,
            uart_sock=uart_sock,
            stats=stats,
            max_sessions=1,
            serial_port=slave_path,
            baud=115200,
        )
        t.join(timeout=2.0)
        master_fd = -1  # already closed by mcu_writer
        assert rc == 0
        assert stats["boot"] == 1
        assert stats["inference"] == 1
        topics = [t_name for t_name, _, _ in client.events]
        assert topics == ["virtedge/stm32-hw/status", "virtedge/stm32-hw/boot", "virtedge/stm32-hw/inference"]
    finally:
        os.close(slave_fd)
        if master_fd >= 0:
            os.close(master_fd)


def test_bridge_auto_reconnect_over_loopback_tcp():
    """真实 loopback TCP 断线重连测试：断开 -> 发布 offline -> 自动重连 -> 恢复 online 与双向收发。"""
    import json
    import socket
    import threading
    import protocol

    class FakePublishInfo:
        def wait_for_publish(self, timeout=None):
            return None

    class FakeMqttClient:
        def __init__(self):
            self.events: list[tuple[str, str | bytes, bool]] = []
            self._lock = threading.Lock()

        def publish(self, topic, payload, qos=0, retain=False):
            with self._lock:
                self.events.append((topic, payload, retain))
            return FakePublishInfo()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    srv.settimeout(5.0)

    downlink_received: list[bytes] = []
    session2_ready = threading.Event()
    session2_close = threading.Event()

    boot1 = json.dumps({
        "boot": True, "fw": "test", "n": 0, "threshold": 3.1, "clk": "systick", "cpu_hz": 168_000_000,
    }) + "\r\n"
    ready1 = json.dumps({"stream_ready": True, "frame_bytes": 2058, "ctrl_bytes": 24}) + "\r\n"
    inf1 = json.dumps({
        "seq": 1, "sc": 1, "label": 0, "score": 0.42, "anomaly": False,
        "feat_cyc": 77306, "inf_cyc": 16538, "stream": True, "q_out": [0, 1],
    }) + "\r\n"
    inf2 = json.dumps({
        "seq": 2, "sc": 1, "label": 1, "score": 9.8, "anomaly": True,
        "feat_cyc": 77306, "inf_cyc": 16538, "stream": True, "q_out": [2, 3],
    }) + "\r\n"

    def server_worker():
        try:
            # 会话 1：发送 boot/stream_ready/inference 后主动断开 TCP，模拟串口掉线或 Renode 重启
            c1, _ = srv.accept()
            with c1:
                c1.sendall((boot1 + ready1 + inf1).encode("utf-8"))
            # 会话 2：等待 bridge 自动重连，发送第 2 帧并接收一条宿主机下行控制帧
            c2, _ = srv.accept()
            with c2:
                c2.settimeout(3.0)
                c2.sendall((boot1 + inf2).encode("utf-8"))
                session2_ready.set()
                try:
                    rx = c2.recv(64)
                    if rx:
                        downlink_received.append(rx)
                except OSError:
                    pass
                session2_close.wait(timeout=2.0)
        finally:
            srv.close()

    t_srv = threading.Thread(target=server_worker, daemon=True)
    t_srv.start()

    client = FakeMqttClient()
    sock_lock = threading.Lock()
    uart_sock: list[socket.socket | None] = [None]
    stats = {
        "boot": 0, "inference": 0, "summary": 0, "stream_ready": 0,
        "stream_error": 0, "ctrl_ack": 0, "cal_done": 0,
        "rx_frames": 0, "mcu_cmds": 0, "invalid": 0, "reconnects": 0,
    }

    expected_cmd = protocol.pack_mcu_cmd_json(99, {"op": "get_state"})

    def downlink_sender():
        if session2_ready.wait(timeout=3.0):
            import time
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with sock_lock:
                    s = uart_sock[0]
                    if s is not None:
                        s.sendall(expected_cmd)
                        break
                time.sleep(0.005)
            session2_close.set()

    t_tx = threading.Thread(target=downlink_sender, daemon=True)
    t_tx.start()

    rc = bridge.run_uart_bridge_loop(
        client=client,
        device="test-dev",
        uart_host="127.0.0.1",
        uart_port=port,
        connect_timeout=3.0,
        auto_reconnect=True,
        reconnect_delay=0.03,
        exit_on_done=False,
        sock_lock=sock_lock,
        uart_sock=uart_sock,
        stats=stats,
        max_sessions=2,
    )
    t_tx.join(timeout=3.0)
    t_srv.join(timeout=3.0)

    assert rc == 0
    assert stats["reconnects"] == 1
    assert stats["boot"] == 2
    assert stats["stream_ready"] == 1
    assert stats["inference"] == 2
    assert downlink_received == [expected_cmd]

    statuses = [payload for topic, payload, _ in client.events if topic == "virtedge/test-dev/status"]
    assert statuses == ["online", "offline", "online"]
    cleared_ready = [payload for topic, payload, _ in client.events if topic == "virtedge/test-dev/stream_ready"]
    assert cleared_ready[-1] == b""

