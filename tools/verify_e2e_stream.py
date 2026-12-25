#!/usr/bin/env python3
"""端到端 UART RX 流式推理验证：

在 Renode + bridge.py + Mosquitto 运行就绪后：
1. 等待 virtedge/<device>/stream_ready；
2. 故意发送 1 帧 CRC 破坏的二进制帧，验证固件返回 stream_error ("error":"crc") 且不死锁；
3. 从真实 3 hp 干净正常/故障测试向量（与 golden.json 对应）抽取若干帧，逐帧经 MQTT rx/frame
   下发到 Renode USART2 RX，检查固件返回的 stream=true 推理结果：
   - 全部无超时到达；
   - q_out 与 golden.json 逐位误差 <= 1 LSB；
   - 正常/故障异常判定 100% 匹配 golden。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import threading
import time

import paho.mqtt.client as mqtt

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
import protocol  # noqa: E402


def load_golden_vectors(vectors_c: pathlib.Path, golden_json: pathlib.Path) -> list[tuple[list[int], dict]]:
    golden = json.loads(golden_json.read_text(encoding="utf-8"))["vectors"]
    text = vectors_c.read_text(encoding="utf-8")
    m = re.search(r"g_test_vectors\s*\[[^\]]+\]\s*\[[^\]]+\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not m:
        raise ValueError(f"cannot locate g_test_vectors in {vectors_c}")
    rows = re.findall(r"\{([^{}]+)\}", m.group(1))
    assert len(rows) == len(golden)
    return [([int(x) for x in r.split(",")], g) for r, g in zip(rows, golden)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="virtedge-01")
    ap.add_argument("--vectors-c", type=pathlib.Path, default=ROOT / "firmware" / "model" / "test_vectors.c")
    ap.add_argument("--golden", type=pathlib.Path, default=ROOT / "training" / "artifacts" / "golden.json")
    ap.add_argument("--n-per-class", type=int, default=5, help="正常与故障各抽几帧流式验证")
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--frame-timeout", type=float, default=15.0)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    pairs = load_golden_vectors(args.vectors_c, args.golden)
    norms = [(s, g) for s, g in pairs if g.get("scenario") == "cross_load_3hp_clean" and g["label"] == 0][:args.n_per_class]
    faults = [(s, g) for s, g in pairs if g.get("scenario") == "cross_load_3hp_clean" and g["label"] == 1][:args.n_per_class]
    selected = [x for pair in zip(norms, faults) for x in pair]

    base = f"virtedge/{args.device}"
    ready_evt = threading.Event()
    wait_lock = threading.Lock()
    wait_seq: list[int | None] = [None]
    wait_evt = threading.Event()
    wait_res: list[tuple[str, dict] | None] = [None]

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"e2e-stream-{args.device}-{os.getpid()}")

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(f"{base}/stream_ready", qos=1)
        c.subscribe(f"{base}/inference", qos=0)
        c.subscribe(f"{base}/stream_error", qos=1)

    def on_message(c, userdata, msg):
        kind = msg.topic.removeprefix(base + "/")
        if kind == "stream_ready":
            if msg.payload:
                ready_evt.set()
            return
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        with wait_lock:
            if wait_seq[0] is not None and data.get("seq") == wait_seq[0]:
                wait_res[0] = (kind, data)
                wait_evt.set()

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
    client.loop_start()

    if not ready_evt.wait(timeout=args.ready_timeout):
        print(json.dumps({"passed": False, "error": "timeout waiting for stream_ready"}))
        client.loop_stop()
        client.disconnect()
        return 1

    def send_and_wait(seq: int, payload: bytes):
        with wait_lock:
            wait_seq[0] = seq
            wait_res[0] = None
            wait_evt.clear()
        client.publish(f"{base}/rx/frame", payload, qos=1)
        if not wait_evt.wait(timeout=args.frame_timeout):
            return None, None
        return wait_res[0]

    # 1. 故意发送带前导杂字节 + CRC 损坏的帧，验证帧头重同步与 CRC 拦截
    bad_seq = 9000
    bad_frame = bytearray(protocol.pack_frame(bad_seq, selected[0][0], label=0, sc=1))
    bad_frame[200] ^= 0xFF
    kind_bad, msg_bad = send_and_wait(bad_seq, b"\x00\x56\x99" + bytes(bad_frame))
    crc_rejected = (kind_bad == "stream_error" and (msg_bad or {}).get("error") == "crc")

    # 2. 发送真实 3 hp 正常/故障帧并逐位比对 golden
    max_q_diff = 0
    matched = 0
    received = 0
    for idx, (samples, g) in enumerate(selected):
        seq = 10000 + idx
        frame = protocol.pack_frame(seq, samples, label=g["label"], sc=g["scenario_id"])
        kind, resp = send_and_wait(seq, frame)
        if kind != "inference" or not resp or not resp.get("stream"):
            continue
        received += 1
        d = max(abs(int(a) - int(b)) for a, b in zip(g["q_out"], resp["q_out"]))
        if d > max_q_diff:
            max_q_diff = d
        if bool(resp["anomaly"]) == bool(g["anomaly"]):
            matched += 1

    client.loop_stop()
    client.disconnect()

    ok = crc_rejected and received == len(selected) and matched == len(selected) and max_q_diff <= 1
    result = {
        "device": args.device,
        "crc_error_rejected": crc_rejected,
        "stream_sent": len(selected),
        "stream_received": received,
        "decision_matched": matched,
        "max_q_out_diff": max_q_diff,
        "passed": ok,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
