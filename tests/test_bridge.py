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
    assert isinstance(snap["instance_id"], str) and len(snap["instance_id"]) >= 16
    assert store.snapshot("virtedge-01", since=0)["instance_id"] == snap["instance_id"]
    restarted_store = dashboard_server.MqttStore("127.0.0.1", 1883)
    assert restarted_store.snapshot("virtedge-01", since=0)["instance_id"] != snap["instance_id"]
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


def test_dashboard_reconnect_preserves_history_http_and_ws():
    """直接执行 host/dashboard/index.html 真实前端脚本，验证同设备重连与跨设备切换不丢失历史。

    覆盖小克复现的 600 条推理记录场景：
    1. HTTP 模式（服务端仅保留最近 400 条）：点击「连接」或在设备框回车重连同一设备，
       保留全部 600 条历史与导出记录（不被截断为 400 条、不重复、后续增量正常续接）；
    2. 多设备切换：切至第二台设备显示该设备数据，切回原设备完整恢复原设备未导出历史，
       清空当前设备不影响其他设备缓存；
    3. 离线静态 WebSocket 模式：重连同一设备保留全部 600 条历史，多设备切换互不丢失。
    """
    import json
    import re
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available")

    html = (ROOT / "host" / "dashboard" / "index.html").read_text(encoding="utf-8")
    m = re.search(r"<script>(.*?)</script>\s*</body>", html, re.S)
    assert m, "inline dashboard <script> not found"
    script_src = m.group(1)

    harness = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const scriptSrc = fs.readFileSync(process.argv[2], "utf8");

function makeMockEnv({ httpMode }) {
  const elements = new Map();
  const downloaded = [];
  const blobs = new Map();
  let blobSeq = 0;

  function makeEl(tag, id = "") {
    const el = {
      tagName: tag.toUpperCase(),
      id,
      value: "",
      className: "",
      textContent: "",
      _innerHTML: "",
      children: [],
      options: [],
      listeners: {},
      addEventListener(ev, fn) {
        (this.listeners[ev] ||= []).push(fn);
      },
      dispatch(ev, payload = {}) {
        for (const fn of (this.listeners[ev] || [])) fn(payload);
      },
      appendChild(child) {
        if (child && child._isFragment) {
          for (const c of child.children) this.appendChild(c);
          child.children = [];
          return child;
        }
        this.children.push(child);
        if (this.tagName === "DATALIST" && child.tagName === "OPTION") {
          this.options.push(child);
        }
        return child;
      },
      prepend(child) {
        this.children.unshift(child);
      },
      removeChild(child) {
        const idx = this.children.indexOf(child);
        if (idx >= 0) this.children.splice(idx, 1);
      },
      get lastChild() {
        return this.children[this.children.length - 1] || null;
      },
      click() {
        if (this.tagName === "A" && this.href && this.download) {
          downloaded.push({ filename: this.download, content: blobs.get(this.href) || "" });
          return;
        }
        this.dispatch("click", {});
      },
    };
    Object.defineProperty(el, "innerHTML", {
      get() { return el._innerHTML; },
      set(v) { el._innerHTML = String(v); if (v === "") el.children = []; },
    });
    if (id) elements.set(id, el);
    return el;
  }

  const presetIds = [
    ["ws-url", "input", "ws://localhost:9001"],
    ["dev-id", "input", "virtedge-01"],
    ["dev-list", "datalist", ""],
    ["btn-connect", "button", ""],
    ["btn-clear", "button", ""],
    ["btn-export-csv", "button", ""],
    ["btn-export-json", "button", ""],
    ["btn-pause", "button", ""],
    ["btn-cal-start", "button", ""],
    ["btn-cal-restore", "button", ""],
    ["btn-cal-reset", "button", ""],
    ["btn-flash-save", "button", ""],
    ["btn-flash-erase", "button", ""],
    ["mode-auto", "button", ""],
    ["mode-normal", "button", ""],
    ["mode-fault", "button", ""],
    ["snr-select", "select", "clean"],
    ["shift-select", "select", "1.0"],
    ["debounce-select", "select", "1:1"],
    ["thr-static", "button", ""],
    ["thr-snr_lut", "button", ""],
    ["thr-asset", "button", ""],
    ["thr-asset_snr", "button", ""],
    ["mqtt-pill", "span", ""], ["mqtt-state", "span", ""],
    ["dev-pill", "span", ""], ["dev-state", "span", ""],
    ["stream-pill", "span", ""], ["stream-state", "span", ""],
    ["cal-pill", "span", ""], ["cal-state", "span", ""],
    ["hw-pill", "span", ""], ["hw-state", "span", ""],
    ["stream-cfg-hint", "span", ""], ["thr-cfg-hint", "span", ""],
    ["chart-hint", "span", ""], ["summary-line", "span", ""],
    ["kpi-count", "div", "0"], ["kpi-fw", "div", ""],
    ["kpi-anom", "div", "0"], ["kpi-cm", "div", ""],
    ["kpi-score", "div", ""], ["kpi-thr", "div", ""],
    ["kpi-inf", "div", ""], ["kpi-feat", "div", ""],
    ["kpi-arena", "div", ""], ["kpi-clk", "div", ""],
    ["scoreChart", "canvas", ""], ["cycChart", "canvas", ""],
    ["event-body", "tbody", ""],
  ];
  for (const [id, tag, val] of presetIds) {
    const el = makeEl(tag, id);
    el.value = val;
  }
  const opt1 = makeEl("option"); opt1.value = "virtedge-01";
  elements.get("dev-list").appendChild(opt1);
  for (const v of ["1.0", "2.0", "2.5"]) {
    const o = makeEl("option"); o.value = v; elements.get("shift-select").options.push(o);
  }
  for (const v of ["1:1", "2:3", "3:3"]) {
    const o = makeEl("option"); o.value = v; elements.get("debounce-select").options.push(o);
  }

  const body = makeEl("body");
  const document = {
    body,
    getElementById(id) { return elements.get(id) || makeEl("div", id); },
    createElement(tag) { return makeEl(tag); },
    createDocumentFragment() { return { _isFragment: true, children: [], appendChild(c) { this.children.push(c); } }; },
  };

  const charts = [];
  class Chart {
    constructor(el, cfg) { this.el = el; this.data = cfg.data; this.updates = 0; charts.push(this); }
    update() { this.updates++; }
  }

  // 模拟服务端 400 条上限环形缓冲 + 实例标识
  let serverInstanceId = "inst-1";
  const serverDevices = new Map();
  function restartServer(nextInstanceId) {
    serverInstanceId = nextInstanceId;
    serverDevices.clear();
  }
  function ensureDev(dev) {
    if (!serverDevices.has(dev)) {
      serverDevices.set(dev, { nextId: 1, events: [], status: "online", stream_ready: true, boot: { fw: "test", n: 300, threshold: 3.2189, cpu_hz: 168000000, arena_used: 2260, arena_size: 3072, clk: "systick" } });
    }
    return serverDevices.get(dev);
  }
  function pushServerEvents(dev, count, startSeq = 0) {
    const d = ensureDev(dev);
    for (let i = 0; i < count; i++) {
      const id = d.nextId++;
      d.events.push({
        _id: id, seq: startSeq + i, sc: 1, label: i % 10 === 0 ? 1 : 0,
        score: i % 10 === 0 ? 8.5 : 0.42, thr: 3.2189, snr: 15.0, bin: 0,
        mode: 1, cal: 0, anomaly: i % 10 === 0, feat_cyc: 77305, inf_cyc: 16538, stream: true, ts: 1700000000 + id,
      });
      if (d.events.length > 400) d.events.shift();
    }
  }

  const intervals = new Map();
  let intervalSeq = 1;
  const wsClients = [];
  const mqtt = {
    connect(url) {
      const c = {
        url, connected: true, ended: false, subs: [], handlers: {},
        on(ev, fn) { (this.handlers[ev] ||= []).push(fn); },
        emit(ev, ...args) { for (const fn of (this.handlers[ev] || [])) fn(...args); },
        subscribe(t) { this.subs.push(t); },
        publish() {},
        end() { this.ended = true; this.connected = false; this.emit("close"); },
      };
      wsClients.push(c);
      queueMicrotask(() => { if (!c.ended) c.emit("connect"); });
      return c;
    },
  };

  async function fetchMock(rawUrl) {
    if (!httpMode) return { ok: false, status: 404 };
    const u = new URL(rawUrl, "http://localhost:8080");
    if (u.pathname === "/api/state") {
      const dev = u.searchParams.get("device") || "virtedge-01";
      const since = Number(u.searchParams.get("since") || "0");
      const d = ensureDev(dev);
      const evts = d.events.filter(e => e._id > since);
      const inst = serverInstanceId;
      return {
        ok: true, status: 200,
        async json() {
          return {
            instance_id: inst,
            mqtt_connected: true, device: dev, known_devices: [...serverDevices.keys()].sort(),
            status: d.status, boot: d.boot, summary: null, stream_ready: d.stream_ready,
            stream_cfg: null, ctrl_ack: null, cal_done: null, last_id: d.nextId - 1, events: evts,
          };
        },
      };
    }
    return { ok: true, status: 200, async json() { return { ok: true }; } };
  }

  const localStore = new Map();
  class MockBlob {
    constructor(parts) { this._text = parts.join(""); }
  }
  const URLMock = {
    createObjectURL(blob) { const u = `blob:mock/${++blobSeq}`; blobs.set(u, blob._text); return u; },
    revokeObjectURL() {},
  };

  const sandbox = {
    console, document, Chart, mqtt, fetch: fetchMock,
    location: { protocol: httpMode ? "http:" : "file:", hostname: "localhost", search: "" },
    URLSearchParams, Blob: MockBlob, URL: URLMock,
    localStorage: { getItem: k => localStore.get(k) ?? null, setItem: (k, v) => localStore.set(k, String(v)) },
    setInterval(fn) { const id = intervalSeq++; intervals.set(id, fn); return id; },
    clearInterval(id) { intervals.delete(id); },
    setTimeout(fn) { return 0; },
    clearTimeout() {},
  };
  vm.createContext(sandbox);
  vm.runInContext(scriptSrc, sandbox);

  async function flush() {
    for (let i = 0; i < 8; i++) await Promise.resolve();
  }
  async function tickHttpPoll() {
    for (const fn of [...intervals.values()]) await fn();
    await flush();
  }

  return { elements, charts, downloaded, pushServerEvents, restartServer, wsClients, flush, tickHttpPoll };
}

(async () => {
  // 1. HTTP 模式：600 条记录（超过服务端 400 条上限）同设备重连 + 多设备切换 + 显式清空
  const h = makeMockEnv({ httpMode: true });
  h.pushServerEvents("virtedge-01", 250, 0);
  await h.flush();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "250");

  // 再追加 350 条，服务端只剩 _id 201..600（400 条），客户端累计 600 条
  h.pushServerEvents("virtedge-01", 350, 250);
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "600");
  assert.strictEqual(h.charts[0].data.labels.length, 120);
  assert.strictEqual(h.elements.get("event-body").children.length, 60);

  // 点击「连接」按钮重连同一设备：绝不清空、绝不截断为 400 条
  h.elements.get("btn-connect").click();
  await h.flush();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "600");

  // 在设备输入框按 Enter 重连同一设备：依然保留全部 600 条
  h.elements.get("dev-id").dispatch("keydown", { key: "Enter" });
  await h.flush();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "600");

  // 重连后增量续接 3 条 -> 603 条，导出 CSV 校验无丢帧、无重复
  h.pushServerEvents("virtedge-01", 3, 600);
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "603");
  h.elements.get("btn-export-csv").click();
  const csv1 = h.downloaded[h.downloaded.length - 1];
  assert.strictEqual(csv1.filename, "virtedge-virtedge-01.csv");
  const lines1 = csv1.content.trim().split("\n");
  assert.strictEqual(lines1.length, 604); // header + 603 rows
  assert.ok(lines1[1].startsWith("0,"));
  assert.ok(lines1[603].startsWith("602,"));

  // 切换到 virtedge-02：仅切换视图，不丢弃 virtedge-01 的 603 条未导出历史
  h.pushServerEvents("virtedge-02", 12, 1000);
  h.elements.get("dev-id").value = "virtedge-02";
  h.elements.get("dev-id").dispatch("keydown", { key: "Enter" });
  await h.flush();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "12");
  assert.strictEqual(h.charts[0].data.labels.length, 12);
  assert.strictEqual(h.elements.get("event-body").children.length, 12);

  // 切回 virtedge-01：完整恢复 603 条历史、图表与表格
  h.elements.get("dev-id").value = "virtedge-01";
  h.elements.get("btn-connect").click();
  await h.flush();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "603");
  assert.strictEqual(h.charts[0].data.labels.length, 120);
  assert.strictEqual(h.elements.get("event-body").children.length, 60);
  h.elements.get("btn-export-csv").click();
  assert.strictEqual(h.downloaded[h.downloaded.length - 1].content.trim().split("\n").length, 604);

  // 点击「清空」仅清空当前设备，且不回放旧事件，不影响 virtedge-02
  h.elements.get("btn-clear").click();
  await h.tickHttpPoll();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "0");
  h.elements.get("dev-id").value = "virtedge-02";
  h.elements.get("btn-connect").click();
  await h.flush();
  assert.strictEqual(h.elements.get("kpi-count").textContent, "12");

  // 2. 离线静态 WebSocket 模式：600 条记录重连同一设备不清空 + 跨设备切换互不丢失
  const w = makeMockEnv({ httpMode: false });
  await w.flush();
  const c1 = w.wsClients[w.wsClients.length - 1];
  for (let i = 0; i < 600; i++) {
    c1.emit("message", "virtedge/virtedge-01/inference", Buffer.from(JSON.stringify({
      seq: i, sc: 1, label: 0, score: 0.5, thr: 3.2, snr: 15.0, bin: 0,
      mode: 1, cal: 0, anomaly: false, feat_cyc: 77305, inf_cyc: 16538, stream: true, ts: 1700000000 + i,
    })));
  }
  assert.strictEqual(w.elements.get("kpi-count").textContent, "600");

  // WS 模式下点击「连接」与回车重连同一设备：保留全部 600 条
  w.elements.get("btn-connect").click();
  await w.flush();
  assert.strictEqual(w.elements.get("kpi-count").textContent, "600");
  w.elements.get("dev-id").dispatch("keydown", { key: "Enter" });
  await w.flush();
  assert.strictEqual(w.elements.get("kpi-count").textContent, "600");

  // 重连后的新消息继续追加至 601
  const cRe = w.wsClients[w.wsClients.length - 1];
  cRe.emit("message", "virtedge/virtedge-01/inference", Buffer.from(JSON.stringify({
    seq: 600, sc: 1, label: 1, score: 9.1, thr: 3.2, snr: 15.0, bin: 0,
    mode: 1, cal: 0, anomaly: true, feat_cyc: 77305, inf_cyc: 16538, stream: true, ts: 1700000600,
  })));
  assert.strictEqual(w.elements.get("kpi-count").textContent, "601");

  // WS 模式切换至 virtedge-02 再切回 virtedge-01：双方历史均完整保留
  w.elements.get("dev-id").value = "virtedge-02";
  w.elements.get("dev-id").dispatch("keydown", { key: "Enter" });
  await w.flush();
  assert.strictEqual(w.elements.get("kpi-count").textContent, "0");
  const c2 = w.wsClients[w.wsClients.length - 1];
  for (let i = 0; i < 5; i++) {
    c2.emit("message", "virtedge/virtedge-02/inference", Buffer.from(JSON.stringify({
      seq: i, sc: 1, label: 0, score: 0.4, thr: 3.2, snr: 15.0, bin: 0,
      mode: 1, cal: 0, anomaly: false, feat_cyc: 77305, inf_cyc: 16538, stream: true, ts: 1700001000 + i,
    })));
  }
  assert.strictEqual(w.elements.get("kpi-count").textContent, "5");

  w.elements.get("dev-id").value = "virtedge-01";
  w.elements.get("btn-connect").click();
  await w.flush();
  assert.strictEqual(w.elements.get("kpi-count").textContent, "601");
  w.elements.get("btn-export-csv").click();
  const wsCsv = w.downloaded[w.downloaded.length - 1];
  assert.strictEqual(wsCsv.filename, "virtedge-virtedge-01.csv");
  assert.strictEqual(wsCsv.content.trim().split("\n").length, 602); // header + 601 rows

  // 3. 服务端重启（小克复现场景）：切到设备 B 期间服务重启，设备 A 新编号 (30) 超过旧编号 (10)，切回设备 A 零漏帧
  const r = makeMockEnv({ httpMode: true });
  r.pushServerEvents("virtedge-01", 10, 0);
  await r.flush();
  await r.tickHttpPoll();
  assert.strictEqual(r.elements.get("kpi-count").textContent, "10");

  // 切到设备 B 并轮询
  r.pushServerEvents("virtedge-02", 4, 50);
  r.elements.get("dev-id").value = "virtedge-02";
  r.elements.get("dev-id").dispatch("keydown", { key: "Enter" });
  await r.flush();
  await r.tickHttpPoll();
  assert.strictEqual(r.elements.get("kpi-count").textContent, "4");

  // 服务端重启为 inst-2：设备 B 先感知 inst-2，同时设备 A 产生 30 条新记录 (_id 1..30, seq 100..129)
  r.restartServer("inst-2");
  r.pushServerEvents("virtedge-02", 2, 60);
  r.pushServerEvents("virtedge-01", 30, 100);
  await r.tickHttpPoll();
  assert.strictEqual(r.elements.get("kpi-count").textContent, "6");

  // 切回设备 A：保留旧 10 条 (seq 0..9) + 完整拉取新 30 条 (seq 100..129，绝不跳过最早 10 条 100..109)
  r.elements.get("dev-id").value = "virtedge-01";
  r.elements.get("btn-connect").click();
  await r.flush();
  await r.tickHttpPoll();
  assert.strictEqual(r.elements.get("kpi-count").textContent, "40");
  r.elements.get("btn-export-csv").click();
  const restartRows = r.downloaded[r.downloaded.length - 1].content.trim().split("\n").slice(1);
  const restartSeqs = restartRows.map(line => Number(line.split(",")[0]));
  const expectedSeqs1 = [
    ...Array.from({ length: 10 }, (_, i) => i),
    ...Array.from({ length: 30 }, (_, i) => 100 + i),
  ];
  assert.deepStrictEqual(restartSeqs, expectedSeqs1);

  // 同设备在线期间服务端再次重启为 inst-3 且新编号 (45) >= 旧编号 (30)：同样零漏帧
  r.restartServer("inst-3");
  r.pushServerEvents("virtedge-01", 45, 200);
  await r.tickHttpPoll();
  assert.strictEqual(r.elements.get("kpi-count").textContent, "85");
  r.elements.get("btn-export-csv").click();
  const restartRows2 = r.downloaded[r.downloaded.length - 1].content.trim().split("\n").slice(1);
  const restartSeqs2 = restartRows2.map(line => Number(line.split(",")[0]));
  assert.deepStrictEqual(restartSeqs2, [
    ...expectedSeqs1,
    ...Array.from({ length: 45 }, (_, i) => 200 + i),
  ]);

  console.log(JSON.stringify({ http_preserved: 603, ws_preserved: 601, restart_preserved: 85, ok: true }));
})().catch((err) => { console.error(err); process.exit(1); });
"""

    import tempfile

    with tempfile.TemporaryDirectory(prefix="ve_dash_test_") as td:
        tdir = pathlib.Path(td)
        js_file = tdir / "dashboard_inline.js"
        runner_file = tdir / "runner.js"
        js_file.write_text(script_src, encoding="utf-8")
        runner_file.write_text(harness, encoding="utf-8")
        proc = subprocess.run(
            [node_bin, str(runner_file), str(js_file)],
            capture_output=True, text=True, timeout=20,
        )
        assert proc.returncode == 0, f"node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out == {"http_preserved": 603, "ws_preserved": 601, "restart_preserved": 85, "ok": True}


