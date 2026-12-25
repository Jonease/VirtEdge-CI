#!/usr/bin/env python3
"""虚拟 MCU 串口 -> MQTT 桥接。

Renode 把 USART2 暴露成 TCP 服务端（默认 3456）。本程序连接该端口，逐行读取固件输出的 JSON，
校验字段后发布到 MQTT：

    virtedge/<device>/status     "online" / "offline"（retained，遗嘱消息）
    virtedge/<device>/boot       启动信息（retained）
    virtedge/<device>/inference  每个窗口的检测结果
    virtedge/<device>/summary    一轮测试的汇总（retained）

CI 中可用 --exit-on-done 在收到汇总行后退出，并用 --log 保存原始串口输出。
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time

import paho.mqtt.client as mqtt

INFERENCE_FIELDS = {"seq": int, "label": int, "score": (int, float), "anomaly": bool,
                    "feat_cyc": int, "inf_cyc": int, "q_out": list}
BOOT_FIELDS = {"fw": str, "n": int, "threshold": (int, float), "clk": str, "cpu_hz": int}
DONE_FIELDS = {"n": int, "tp": int, "fp": int, "tn": int, "fn": int, "inf_cyc_avg": int}


def classify(msg: dict) -> str | None:
    """返回消息类型；字段不合法时返回 None。"""
    if msg.get("boot") is True:
        kind, spec = "boot", BOOT_FIELDS
    elif msg.get("done") is True:
        if "error" in msg:
            return "summary"
        kind, spec = "summary", DONE_FIELDS
    elif "seq" in msg:
        kind, spec = "inference", INFERENCE_FIELDS
    else:
        return None
    for key, typ in spec.items():
        if key not in msg or not isinstance(msg[key], typ) or (typ is int and isinstance(msg[key], bool)):
            return None
    return kind


def connect_uart(host: str, port: int, timeout: float) -> socket.socket:
    deadline = time.monotonic() + timeout
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(None)
            print(f"[bridge] connected to uart {host}:{port}", flush=True)
            return s
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def lines(sock: socket.socket):
    buf = b""
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            if buf:
                yield buf
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line


def _telnet_reply(data: bytes) -> bytes:
    """回应 Renode monitor 的最小 Telnet 选项协商（DO->WILL, WILL->DO）。"""
    reply = bytearray()
    i = 0
    while i + 2 < len(data):
        if data[i] == 0xFF:
            cmd, opt = data[i + 1], data[i + 2]
            if cmd == 0xFD:  # DO -> WILL
                reply += bytes([0xFF, 0xFB, opt])
            elif cmd == 0xFB:  # WILL -> DO
                reply += bytes([0xFF, 0xFD, opt])
            i += 3
        else:
            i += 1
    return bytes(reply)


def trigger_renode_start(spec: str, timeout: float) -> None:
    host, port_s = spec.rsplit(":", 1)
    port = int(port_s)
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=5) as s:
                s.settimeout(1.0)
                buf = b""
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    try:
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        rep = _telnet_reply(chunk)
                        if rep:
                            s.sendall(rep)
                        buf += chunk
                        if b"(virtedge)" in buf or b"(monitor)" in buf:
                            break
                    except socket.timeout:
                        break
                s.sendall(b"start\r\n")
                resp = b""
                t1 = time.monotonic()
                while time.monotonic() - t1 < 3.0:
                    try:
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        resp += chunk
                        if b"Starting emulation" in resp or b"(virtedge)" in resp:
                            break
                    except socket.timeout:
                        break
            print(f"[bridge] sent 'start' to renode monitor {host}:{port}", flush=True)
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uart-host", default="localhost")
    ap.add_argument("--uart-port", type=int, default=3456)
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="virtedge-01")
    ap.add_argument("--connect-timeout", type=float, default=60.0)
    ap.add_argument("--renode-monitor", help="可选：Renode monitor 地址 host:port；连上串口后自动发送 start 避免丢行")
    ap.add_argument("--log", help="把原始串口行追加写入该文件")
    ap.add_argument("--exit-on-done", action="store_true", help="收到汇总行后退出（CI 用）")
    args = ap.parse_args()

    base = f"virtedge/{args.device}"
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"bridge-{args.device}")
    client.will_set(f"{base}/status", "offline", qos=1, retain=True)
    deadline = time.monotonic() + args.connect_timeout
    while True:
        try:
            client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    client.loop_start()
    client.publish(f"{base}/status", "online", qos=1, retain=True)
    print(f"[bridge] connected to mqtt {args.mqtt_host}:{args.mqtt_port}, topic prefix {base}", flush=True)

    log = open(args.log, "a", encoding="utf-8") if args.log else None
    stats = {"boot": 0, "inference": 0, "summary": 0, "invalid": 0}
    rc = 0
    try:
        sock = connect_uart(args.uart_host, args.uart_port, args.connect_timeout)
        if args.renode_monitor:
            trigger_renode_start(args.renode_monitor, args.connect_timeout)
        for raw in lines(sock):
            text = raw.decode("utf-8", errors="replace").strip("\r\n\x00 ")
            if not text:
                continue
            if log:
                log.write(text + "\n")
                log.flush()
            try:
                msg = json.loads(text)
                kind = classify(msg) if isinstance(msg, dict) else None
            except json.JSONDecodeError:
                kind = None
            if kind is None:
                stats["invalid"] += 1
                print(f"[bridge] invalid line: {text[:120]}", file=sys.stderr, flush=True)
                continue
            stats[kind] += 1
            msg["device"] = args.device
            msg["ts"] = time.time()
            info = client.publish(f"{base}/{kind}", json.dumps(msg, separators=(",", ":")),
                                  qos=1 if kind != "inference" else 0, retain=kind in ("boot", "summary"))
            if kind == "summary":
                info.wait_for_publish(timeout=5)
                print(f"[bridge] summary: {text}", flush=True)
                if args.exit_on_done:
                    break
        else:
            print("[bridge] uart closed", flush=True)
    except KeyboardInterrupt:
        pass
    except OSError as e:
        print(f"[bridge] error: {e}", file=sys.stderr)
        rc = 2
    finally:
        print(f"[bridge] stats: {json.dumps(stats)}", flush=True)
        client.publish(f"{base}/status", "offline", qos=1, retain=True).wait_for_publish(timeout=5)
        client.loop_stop()
        client.disconnect()
        if log:
            log.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
