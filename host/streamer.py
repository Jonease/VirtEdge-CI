#!/usr/bin/env python3
"""实时振动流推送器：从已入库的真实 3 hp 轴承波形中按选定工况、SNR 与异构幅值偏移动态打包二进制帧，
经 MQTT (virtedge/<device>/rx/frame) -> bridge.py -> Renode STM32F407 USART2 RX 推给虚拟 MCU 推理。

同时订阅 virtedge/<device>/cmd，响应 Web 看板的实时控制：
  {"mode": "auto" | "normal" | "fault", "snr_db": null | 15 | 10 | 5 | 0 | -3 | -6,
   "asset_shift": 1.0, "paused": false | true, "interval_ms": 250}

仅依赖 Python 标准库与 paho-mqtt，无需重新下载 CWRU 数据集即可本地与 Docker 运行。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
import threading
import time

import paho.mqtt.client as mqtt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import protocol  # noqa: E402

REF_NORMAL_RMS_G = 0.063550637  # 与 training/train.py 0-2 hp 训练段[:75%]正常基线 RMS 一致
ADC_LSB_PER_G = 2048.0          # 与 firmware/src/features.h FEAT_ADC_SCALE 一致

SNR_TO_SC = {None: 1, 15: 1, 10: 1, 5: 2, 0: 3, -3: 4, -6: 5}


def load_3hp_clean_bank(vectors_c: pathlib.Path, golden_json: pathlib.Path) -> tuple[list[list[int]], list[list[int]]]:
    """从 firmware/model/test_vectors.c 与 training/artifacts/golden.json 提取真实 3 hp 干净正常/故障窗。"""
    golden = json.loads(golden_json.read_text(encoding="utf-8"))["vectors"]
    text = vectors_c.read_text(encoding="utf-8")
    m = re.search(r"g_test_vectors\s*\[[^\]]+\]\s*\[[^\]]+\]\s*=\s*\{(.*?)\n\};", text, re.S)
    if not m:
        raise ValueError(f"cannot locate g_test_vectors in {vectors_c}")
    rows = re.findall(r"\{([^{}]+)\}", m.group(1))
    if len(rows) != len(golden):
        raise ValueError(f"vector count mismatch: C={len(rows)} vs golden={len(golden)}")

    normal_bank: list[list[int]] = []
    fault_bank: list[list[int]] = []
    for row_s, meta in zip(rows, golden):
        if meta.get("scenario") != "cross_load_3hp_clean":
            continue
        samples = [int(x) for x in row_s.split(",")]
        if meta["label"] == 0:
            normal_bank.append(samples)
        else:
            fault_bank.append(samples)
    if not normal_bank or not fault_bank:
        raise ValueError("empty 3hp clean waveform bank")
    return normal_bank, fault_bank


def apply_asset_shift(samples: list[int], gain: float) -> list[int]:
    """模拟异构轴承安装刚度/传感器灵敏度偏移（gain=1.0 时原样返回）。"""
    if abs(gain - 1.0) < 1e-6:
        return samples
    out = []
    for v in samples:
        scaled = int(round(v * gain))
        if scaled < -32768:
            scaled = -32768
        elif scaled > 32767:
            scaled = 32767
        out.append(scaled)
    return out


def inject_awgn(samples: list[int], snr_db: float | None, rng: random.Random) -> list[int]:
    """在 int16 ADC 域叠加固定底噪（以 0-2 hp 正常基线 RMS 为参考）。"""
    if snr_db is None:
        return samples
    sigma_lsb = REF_NORMAL_RMS_G * ADC_LSB_PER_G * (10.0 ** (-snr_db / 20.0))
    out = []
    for v in samples:
        noisy = int(round(v + rng.gauss(0.0, sigma_lsb)))
        if noisy < -32768:
            noisy = -32768
        elif noisy > 32767:
            noisy = 32767
        out.append(noisy)
    return out


def pick_label_for_step(mode: str, step: int) -> int:
    if mode == "normal":
        return 0
    if mode == "fault":
        return 1
    # auto 巡检模式：每 20 窗一周期（12 窗正常 -> 8 窗故障）
    return 0 if (step % 20) < 12 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="virtedge-01")
    ap.add_argument("--vectors-c", type=pathlib.Path, default=ROOT / "firmware" / "model" / "test_vectors.c")
    ap.add_argument("--golden", type=pathlib.Path, default=ROOT / "training" / "artifacts" / "golden.json")
    ap.add_argument("--mode", choices=("auto", "normal", "fault"), default="auto")
    ap.add_argument("--snr-db", type=float, default=None, help="环境底噪 SNR (dB)，省略表示干净信号")
    ap.add_argument("--asset-shift", type=float, default=1.0, help="异构轴承幅值基线偏移倍率（默认 1.0）")
    ap.add_argument("--interval-ms", type=int, default=200, help="帧间等待毫秒数")
    ap.add_argument("--start-seq", type=int, default=1000)
    ap.add_argument("--count", type=int, default=0, help="发送帧数；0 表示持续运行")
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--ready-timeout", type=float, default=120.0)
    ap.add_argument("--frame-timeout", type=float, default=15.0)
    args = ap.parse_args()

    normal_bank, fault_bank = load_3hp_clean_bank(args.vectors_c, args.golden)
    print(f"[streamer] loaded 3hp clean bank: {len(normal_bank)} normal, {len(fault_bank)} fault", flush=True)

    base = f"virtedge/{args.device}"
    cfg_lock = threading.Lock()
    cfg = {
        "mode": args.mode,
        "snr_db": args.snr_db,
        "asset_shift": max(0.25, min(4.0, float(args.asset_shift))),
        "paused": False,
        "interval_ms": max(0, args.interval_ms),
    }

    ready_evt = threading.Event()
    ack_lock = threading.Lock()
    waiting_seq: list[int | None] = [None]
    ack_evt = threading.Event()
    ack_payload: list[dict | None] = [None]

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"streamer-{args.device}-{os.getpid()}")

    def publish_cfg():
        with cfg_lock:
            snap = dict(cfg)
        client.publish(f"{base}/stream_cfg", json.dumps(snap, separators=(",", ":")), qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(f"{base}/stream_ready", qos=1)
        c.subscribe(f"{base}/inference", qos=0)
        c.subscribe(f"{base}/stream_error", qos=1)
        c.subscribe(f"{base}/cmd", qos=1)
        publish_cfg()

    def on_message(c, userdata, msg):
        kind = msg.topic.removeprefix(base + "/")
        if kind == "stream_ready":
            if msg.payload:
                ready_evt.set()
            else:
                ready_evt.clear()
            return
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if kind == "cmd" and isinstance(data, dict):
            with cfg_lock:
                if data.get("mode") in ("auto", "normal", "fault"):
                    cfg["mode"] = data["mode"]
                if "snr_db" in data:
                    val = data["snr_db"]
                    cfg["snr_db"] = None if val in (None, "", "clean") else float(val)
                if "asset_shift" in data and isinstance(data["asset_shift"], (int, float)):
                    cfg["asset_shift"] = max(0.25, min(4.0, float(data["asset_shift"])))
                if "paused" in data and isinstance(data["paused"], bool):
                    cfg["paused"] = data["paused"]
                if "interval_ms" in data and isinstance(data["interval_ms"], (int, float)):
                    cfg["interval_ms"] = max(0, min(5000, int(data["interval_ms"])))
                snap = dict(cfg)
            print(f"[streamer] updated cfg: {snap}", flush=True)
            publish_cfg()
        elif kind in ("inference", "stream_error"):
            with ack_lock:
                if waiting_seq[0] is not None and data.get("seq") == waiting_seq[0]:
                    ack_payload[0] = data
                    ack_evt.set()

    client.on_connect = on_connect
    client.on_message = on_message

    deadline = time.monotonic() + 60.0
    while True:
        try:
            client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    client.loop_start()

    print(f"[streamer] waiting for {base}/stream_ready ...", flush=True)
    if not ready_evt.wait(timeout=args.ready_timeout):
        print("[streamer] timed out waiting for MCU stream_ready", file=sys.stderr, flush=True)
        client.loop_stop()
        client.disconnect()
        return 1
    print("[streamer] MCU stream_ready received, starting live feed", flush=True)

    rng = random.Random(args.seed)
    seq = args.start_seq
    sent = 0
    acked = 0
    errors = 0
    n_idx = 0
    f_idx = 0

    try:
        while args.count == 0 or sent < args.count:
            with cfg_lock:
                mode = cfg["mode"]
                snr_db = cfg["snr_db"]
                asset_shift = cfg["asset_shift"]
                paused = cfg["paused"]
                interval_ms = cfg["interval_ms"]
            if paused:
                time.sleep(0.1)
                continue

            label = pick_label_for_step(mode, sent)
            if label == 0:
                base_samples = normal_bank[n_idx % len(normal_bank)]
                n_idx += 1
            else:
                base_samples = fault_bank[f_idx % len(fault_bank)]
                f_idx += 1

            shifted = apply_asset_shift(base_samples, asset_shift)
            samples = inject_awgn(shifted, snr_db, rng)
            sc_key = None if snr_db is None else int(round(snr_db))
            sc = SNR_TO_SC.get(sc_key, 1)
            frame = protocol.pack_frame(seq, samples, label=label, sc=sc)

            with ack_lock:
                waiting_seq[0] = seq
                ack_payload[0] = None
                ack_evt.clear()

            client.publish(f"{base}/rx/frame", frame, qos=1)
            sent += 1

            if ack_evt.wait(timeout=args.frame_timeout):
                resp = ack_payload[0] or {}
                if "error" in resp:
                    errors += 1
                    print(f"[streamer] seq={seq} MCU error: {resp}", file=sys.stderr, flush=True)
                else:
                    acked += 1
            else:
                errors += 1
                print(f"[streamer] seq={seq} timed out waiting for MCU response", file=sys.stderr, flush=True)

            seq += 1
            if interval_ms > 0 and (args.count == 0 or sent < args.count):
                time.sleep(interval_ms / 1000.0)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"[streamer] done: sent={sent}, acked={acked}, errors={errors}", flush=True)
        client.loop_stop()
        client.disconnect()

    return 0 if errors == 0 and (args.count == 0 or acked == args.count) else 1


if __name__ == "__main__":
    sys.exit(main())
