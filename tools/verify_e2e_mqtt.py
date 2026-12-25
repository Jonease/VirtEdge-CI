#!/usr/bin/env python3
"""端到端链路验证：订阅 MQTT 主题，配合 Renode + bridge.py 检查全部消息无丢包到达。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import paho.mqtt.client as mqtt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="virtedge-01")
    ap.add_argument("--expected", type=int, default=0, help="期望推理条数；0 表示从 boot.n 自动读取")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--ready-file", help="订阅就绪后创建该文件，用于同步启动 bridge")
    args = ap.parse_args()

    prefix = f"virtedge/{args.device}"
    seen_seqs: set[int] = set()
    got_boot = False
    expected_n: int | None = args.expected if args.expected > 0 else None
    got_summary = False
    summary_time: float | None = None
    summary_msg: dict | None = None
    done_evt = threading.Event()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"e2e-sub-{args.device}-{os.getpid()}")

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(f"{prefix}/#", qos=1)

    def on_subscribe(c, userdata, mid, reason_codes, properties):
        if args.ready_file:
            with open(args.ready_file, "w", encoding="utf-8") as f:
                f.write("ready\n")

    def on_message(c, userdata, msg):
        nonlocal got_boot, expected_n, got_summary, summary_time, summary_msg
        kind = msg.topic.removeprefix(prefix + "/")
        if kind == "status":
            return
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if kind == "boot":
            got_boot = True
            if expected_n is None and isinstance(data.get("n"), int) and data["n"] > 0:
                expected_n = data["n"]
        elif kind == "inference" and "seq" in data:
            seen_seqs.add(int(data["seq"]))
        elif kind == "summary":
            got_summary = True
            summary_time = time.monotonic()
            summary_msg = data
        if got_summary and expected_n is not None and len(seen_seqs) >= expected_n:
            done_evt.set()

    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_message = on_message
    client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
    client.loop_start()

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if done_evt.wait(0.2):
            break
        if summary_time is not None and time.monotonic() - summary_time > 2.0:
            break

    client.loop_stop()
    client.disconnect()

    ok = (
        got_boot
        and got_summary
        and expected_n is not None
        and len(seen_seqs) == expected_n
        and (summary_msg or {}).get("errors", 1) == 0
    )
    result = {
        "device": args.device,
        "boot_received": got_boot,
        "summary_received": got_summary,
        "inference_received": len(seen_seqs),
        "inference_expected": expected_n,
        "passed": ok,
    }
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
