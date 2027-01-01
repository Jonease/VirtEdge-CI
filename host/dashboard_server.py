#!/usr/bin/env python3
"""轻量看板静态服务 + 同源 HTTP/MQTT 适配层。

默认静态托管 host/dashboard/；同时连接本地 Mosquitto (1883)，提供：
  GET  /api/state?device=<dev>&since=<id>  返回设备状态、配置、MCU 校准状态与增量推理事件
  POST /api/cmd?device=<dev>               向 virtedge/<dev>/cmd 发布推流器控制指令
  POST /api/mcu_cmd?device=<dev>           向 virtedge/<dev>/mcu_cmd 发布 MCU 自适应阈值控制指令

当浏览器直连 ws://...:9001 被代理/防火墙阻断时，看板会自动回退到同源 HTTP 接口，
后端仍与真实 Mosquitto / bridge.py / streamer.py / Renode 虚拟 MCU 实时交互。
"""
from __future__ import annotations

import argparse
import collections
import functools
import http.server
import json
import os
import pathlib
import threading
import time
import urllib.parse
import uuid

import paho.mqtt.client as mqtt

HERE = pathlib.Path(__file__).resolve().parent
DASHBOARD_DIR = HERE / "dashboard"


class MqttStore:
    def __init__(self, host: str, port: int, max_events: int = 400, instance_id: str | None = None):
        self.lock = threading.Lock()
        self.devices: dict[str, dict] = {}
        self.max_events = max_events
        self.instance_id = instance_id or uuid.uuid4().hex
        self.connected = False
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dash-srv-{os.getpid()}")
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message
        self._host = host
        self._port = port

    def start(self) -> None:
        deadline = time.monotonic() + 30.0
        while True:
            try:
                self.client.connect(self._host, self._port, keepalive=30)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.5)
        self.client.loop_start()

    def stop(self) -> None:
        self.client.loop_stop()
        self.client.disconnect()

    def _dev(self, dev: str) -> dict:
        if dev not in self.devices:
            self.devices[dev] = {
                "status": "offline",
                "boot": None,
                "summary": None,
                "stream_ready": False,
                "stream_cfg": None,
                "stream_error": None,
                "ctrl_ack": None,
                "cal_done": None,
                "next_id": 1,
                "events": collections.deque(maxlen=self.max_events),
            }
        return self.devices[dev]

    def _on_connect(self, c, userdata, flags, reason_code, properties):
        self.connected = True
        c.subscribe("virtedge/#", qos=0)

    def _on_disconnect(self, c, userdata, disconnect_flags, reason_code, properties):
        self.connected = False

    def _on_message(self, c, userdata, msg):
        parts = msg.topic.split("/", 2)
        if len(parts) < 3 or parts[0] != "virtedge":
            return
        dev, kind = parts[1], parts[2]
        text = msg.payload.decode("utf-8", errors="replace").strip()
        with self.lock:
            d = self._dev(dev)
            if kind == "status":
                d["status"] = text or "offline"
                return
            if kind == "stream_ready":
                d["stream_ready"] = len(text) > 0
                return
            if kind in ("ctrl_ack", "cal_done") and not text:
                d[kind] = None
                return
            if not text:
                return
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                return
            if kind == "boot":
                d["boot"] = data
            elif kind == "summary":
                d["summary"] = data
            elif kind == "stream_cfg":
                d["stream_cfg"] = data
            elif kind == "stream_error":
                d["stream_error"] = data
            elif kind == "ctrl_ack":
                d["ctrl_ack"] = data
            elif kind == "cal_done":
                d["cal_done"] = data
            elif kind == "inference":
                eid = d["next_id"]
                d["next_id"] += 1
                d["events"].append({"_id": eid, **data})

    def snapshot(self, dev: str, since: int = 0) -> dict:
        with self.lock:
            d = self._dev(dev)
            evts = [e for e in d["events"] if e["_id"] > since]
            return {
                "instance_id": self.instance_id,
                "mqtt_connected": self.connected,
                "device": dev,
                "known_devices": sorted(self.devices.keys()),
                "status": d["status"],
                "boot": d["boot"],
                "summary": d["summary"],
                "stream_ready": d["stream_ready"],
                "stream_cfg": d["stream_cfg"],
                "stream_error": d["stream_error"],
                "ctrl_ack": d["ctrl_ack"],
                "cal_done": d["cal_done"],
                "last_id": d["next_id"] - 1,
                "events": evts,
            }

    def export_events(self, dev: str) -> list[dict]:
        with self.lock:
            d = self._dev(dev)
            return list(d["events"])

    def send_cmd(self, dev: str, payload: dict) -> None:
        self.client.publish(f"virtedge/{dev}/cmd", json.dumps(payload, separators=(",", ":")), qos=1)

    def send_mcu_cmd(self, dev: str, payload: dict) -> None:
        self.client.publish(f"virtedge/{dev}/mcu_cmd", json.dumps(payload, separators=(",", ":")), qos=1)


def format_events_csv(events: list[dict]) -> str:
    cols = ["seq", "sc", "label", "score", "thr", "snr", "bin", "mode", "cal", "anomaly", "feat_cyc", "inf_cyc", "stream", "ts"]
    lines = [",".join(cols)]
    for ev in events:
        row = []
        for k in cols:
            v = ev.get(k, "")
            if isinstance(v, bool):
                row.append("true" if v else "false")
            elif v is None:
                row.append("")
            else:
                row.append(str(v))
        lines.append(",".join(row))
    return "\n".join(lines) + "\n"


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    store: MqttStore

    def log_message(self, fmt, *args):
        pass  # 保持日志简洁

    def _send_json(self, code: int, obj: dict | list) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/state":
            qs = urllib.parse.parse_qs(parsed.query)
            dev = qs.get("device", ["virtedge-01"])[0]
            try:
                since = int(qs.get("since", ["0"])[0])
            except ValueError:
                since = 0
            self._send_json(200, self.store.snapshot(dev, since))
            return
        if parsed.path == "/api/export":
            qs = urllib.parse.parse_qs(parsed.query)
            dev = qs.get("device", ["virtedge-01"])[0]
            fmt = (qs.get("format") or qs.get("fmt") or ["csv"])[0].lower()
            safe_dev = "".join(c if (c.isalnum() or c in "-_") else "_" for c in dev) or "device"
            events = self.store.export_events(dev)
            if fmt == "json":
                body = json.dumps(events, indent=2, ensure_ascii=False).encode("utf-8")
                ctype = "application/json; charset=utf-8"
                ext = "json"
            else:
                body = format_events_csv(events).encode("utf-8")
                ctype = "text/csv; charset=utf-8"
                ext = "csv"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="virtedge-{safe_dev}.{ext}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/api/cmd", "/api/mcu_cmd"):
            qs = urllib.parse.parse_qs(parsed.query)
            dev = qs.get("device", ["virtedge-01"])[0]
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 8192))
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("not a JSON object")
            except Exception as e:
                self._send_json(400, {"error": str(e)})
                return
            if parsed.path == "/api/mcu_cmd":
                self.store.send_mcu_cmd(dev, payload)
            else:
                self.store.send_cmd(dev, payload)
            self._send_json(200, {"ok": True})
            return
        self._send_json(404, {"error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--dir", type=pathlib.Path, default=DASHBOARD_DIR)
    args = ap.parse_args()

    store = MqttStore(args.mqtt_host, args.mqtt_port)
    store.start()
    handler = functools.partial(DashboardHandler, directory=str(args.dir))
    DashboardHandler.store = store
    httpd = http.server.ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"[dashboard_server] serving {args.dir} on http://{args.bind}:{args.port} (mqtt {args.mqtt_host}:{args.mqtt_port})",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        store.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
