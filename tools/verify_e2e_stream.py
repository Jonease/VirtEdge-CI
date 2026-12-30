#!/usr/bin/env python3
"""端到端 UART RX 流式推理与自适应阈值控制验证：

在 Renode + bridge.py + Mosquitto 运行就绪后：
1. 等待 virtedge/<device>/stream_ready；
2. 故意发送 1 帧 CRC 破坏的二进制帧，验证固件返回 stream_error ("error":"crc") 且不死锁；
3. 抽取真实 3 hp clean 正常/故障帧经 MQTT rx/frame 下发到 Renode USART2 RX，检查：
   - 全部无超时到达；q_out 与 golden.json 逐位误差 <= 1 LSB；异常判定 100% 匹配；
4. 发送 3 hp 0 dB 与 clean 正常帧，验证片上无监督 SNR 估计与 SNR LUT 档位/阈值动态切换；
5. 通过 virtedge/<device>/mcu_cmd 下发 'VC' 控制帧，在虚拟 STM32F407VG 上端到端验证
   按设备在线基线校准闭环（2.5x 异构高基线偏移：静态误报 -> CAL_START(N=8) -> cal_done ->
   后续正常帧零误报、故障帧 100% 召回 -> CAL_RESET 恢复 SNR LUT 模式）。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import threading

import paho.mqtt.client as mqtt

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
import protocol  # noqa: E402
import streamer  # noqa: E402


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
    all_clean_norms = [(s, g) for s, g in pairs if g.get("scenario") == "cross_load_3hp_clean" and g["label"] == 0]
    all_clean_faults = [(s, g) for s, g in pairs if g.get("scenario") == "cross_load_3hp_clean" and g["label"] == 1]
    snr0_norms = [(s, g) for s, g in pairs if g.get("scenario") == "cross_load_3hp_snr0db" and g["label"] == 0][:2]
    norms = all_clean_norms[:args.n_per_class]
    faults = all_clean_faults[:args.n_per_class]
    selected = [x for pair in zip(norms, faults) for x in pair]

    base = f"virtedge/{args.device}"
    ready_evt = threading.Event()
    wait_lock = threading.Lock()
    wait_seq: list[int | None] = [None]
    wait_evt = threading.Event()
    wait_res: list[tuple[str, dict] | None] = [None]

    ctrl_lock = threading.Lock()
    ctrl_seq: list[int | None] = [None]
    ctrl_evt = threading.Event()
    ctrl_res: list[dict | None] = [None]

    cal_done_evt = threading.Event()
    cal_done_msg: list[dict | None] = [None]

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"e2e-stream-{args.device}-{os.getpid()}")

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(f"{base}/stream_ready", qos=1)
        c.subscribe(f"{base}/inference", qos=0)
        c.subscribe(f"{base}/stream_error", qos=1)
        c.subscribe(f"{base}/ctrl_ack", qos=1)
        c.subscribe(f"{base}/cal_done", qos=1)

    def on_message(c, userdata, msg):
        kind = msg.topic.removeprefix(base + "/")
        if kind == "stream_ready":
            if msg.payload:
                ready_evt.set()
            return
        if not msg.payload:
            return
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if kind == "ctrl_ack":
            with ctrl_lock:
                if ctrl_seq[0] is not None and data.get("seq") == ctrl_seq[0]:
                    ctrl_res[0] = data
                    ctrl_evt.set()
            return
        if kind == "cal_done":
            cal_done_msg[0] = data
            cal_done_evt.set()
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

    def send_mcu_cmd(seq: int, cmd: dict) -> dict | None:
        with ctrl_lock:
            ctrl_seq[0] = seq
            ctrl_res[0] = None
            ctrl_evt.clear()
        payload = {"seq": seq, **cmd}
        client.publish(f"{base}/mcu_cmd", json.dumps(payload, separators=(",", ":")), qos=1)
        if not ctrl_evt.wait(timeout=args.frame_timeout):
            return None
        return ctrl_res[0]

    # 1. 故意发送带前导杂字节 + CRC 损坏的帧，验证帧头重同步与 CRC 拦截
    bad_seq = 9000
    bad_frame = bytearray(protocol.pack_frame(bad_seq, selected[0][0], label=0, sc=1))
    bad_frame[200] ^= 0xFF
    kind_bad, msg_bad = send_and_wait(bad_seq, b"\x00\x56\x99" + bytes(bad_frame))
    crc_rejected = (kind_bad == "stream_error" and (msg_bad or {}).get("error") == "crc")

    # 2. 发送真实 3 hp clean 正常/故障帧并逐位比对 golden
    max_q_diff = 0
    matched = 0
    received = 0
    clean_bin_seen = None
    clean_snr_seen = None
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
        if g["label"] == 0 and clean_bin_seen is None:
            clean_bin_seen = resp.get("bin")
            clean_snr_seen = resp.get("snr")

    # 3. 无监督 SNR 分档 LUT 动态切换验证（0 dB 正常帧 vs clean 正常帧）
    snr_lut_ok = True
    snr0_bins = []
    snr0_snrs = []
    for idx, (samples, g) in enumerate(snr0_norms):
        seq = 11000 + idx
        kind, resp = send_and_wait(seq, protocol.pack_frame(seq, samples, label=0, sc=3))
        if kind != "inference" or not resp:
            snr_lut_ok = False
            continue
        snr0_bins.append(resp.get("bin"))
        snr0_snrs.append(resp.get("snr"))
        if resp.get("anomaly") is not False:
            snr_lut_ok = False
        if "threshold" in g and abs(float(resp.get("thr", -1.0)) - float(g["threshold"])) > 1e-3:
            snr_lut_ok = False
    if (
        clean_bin_seen is None
        or clean_snr_seen is None
        or not snr0_bins
        or any(b is None or b <= clean_bin_seen for b in snr0_bins)
        or any(s is None or (clean_snr_seen - s) < 8.0 for s in snr0_snrs)
    ):
        snr_lut_ok = False

    # 4. 控制帧 ('VC') + 按设备在线基线校准闭环验证（模拟 2.5x 高基线异构轴承）
    ack_static = send_mcu_cmd(20001, {"op": "set_mode", "mode": "static"})
    ctrl_ack_ok = bool(ack_static and ack_static.get("ok") is True and ack_static.get("mode") == protocol.THR_MODE_STATIC)

    # 4a. 静态模式下推送 2.5x 偏移正常帧，确认确实存在跨轴承基线静差误报
    shifted_norms = [streamer.apply_asset_shift(s, 2.5) for s, _ in all_clean_norms[:16]]
    shifted_faults = [streamer.apply_asset_shift(s, 2.5) for s, _ in all_clean_faults[:4]]
    static_fp = 0
    for idx in range(4):
        seq = 12000 + idx
        kind, resp = send_and_wait(seq, protocol.pack_frame(seq, shifted_norms[idx], label=0, sc=1))
        if kind == "inference" and resp and resp.get("anomaly") is True:
            static_fp += 1

    # 4b. 启动按设备在线校准 (N=8, asset_snr)
    cal_done_evt.clear()
    cal_done_msg[0] = None
    ack_cal = send_mcu_cmd(20002, {"op": "cal_start", "samples": 8, "target_mode": "asset_snr"})
    ctrl_ack_ok = ctrl_ack_ok and bool(
        ack_cal and ack_cal.get("ok") is True and ack_cal.get("mode") == protocol.THR_MODE_ASSET_SNR
        and ack_cal.get("cal") == 1 and ack_cal.get("cal_target") == 8
    )
    for idx in range(8):
        seq = 12100 + idx
        send_and_wait(seq, protocol.pack_frame(seq, shifted_norms[4 + idx], label=0, sc=1))
    got_cal_done = cal_done_evt.wait(timeout=args.frame_timeout)
    cal_info = cal_done_msg[0] or {}

    # 4c. 校准完成后验证：后续 4 帧 2.5x 正常窗零误报，4 帧 2.5x 故障窗 100% 捕获
    post_cal_fp = 0
    for idx in range(4):
        seq = 12200 + idx
        kind, resp = send_and_wait(seq, protocol.pack_frame(seq, shifted_norms[12 + idx], label=0, sc=1))
        if kind != "inference" or not resp or resp.get("cal") != 2 or resp.get("anomaly") is not False:
            post_cal_fp += 1

    post_cal_tp = 0
    for idx in range(4):
        seq = 12300 + idx
        kind, resp = send_and_wait(seq, protocol.pack_frame(seq, shifted_faults[idx], label=1, sc=1))
        if kind == "inference" and resp and resp.get("cal") == 2 and resp.get("anomaly") is True:
            post_cal_tp += 1

    # 4d. 重置校准并恢复 SNR LUT 模式
    ack_reset = send_mcu_cmd(20003, {"op": "cal_reset"})
    ctrl_ack_ok = ctrl_ack_ok and bool(
        ack_reset and ack_reset.get("ok") is True
        and ack_reset.get("mode") == protocol.THR_MODE_SNR_LUT and ack_reset.get("cal") == 0
    )

    asset_cal_ok = (
        static_fp >= 2
        and got_cal_done
        and cal_info.get("cal_n") == 8
        and float(cal_info.get("alpha", 0.0)) > 1.2
        and post_cal_fp == 0
        and post_cal_tp == 4
    )

    client.loop_stop()
    client.disconnect()

    ok = (
        crc_rejected
        and received == len(selected)
        and matched == len(selected)
        and max_q_diff <= 1
        and snr_lut_ok
        and ctrl_ack_ok
        and asset_cal_ok
    )
    result = {
        "device": args.device,
        "crc_error_rejected": crc_rejected,
        "stream_sent": len(selected),
        "stream_received": received,
        "decision_matched": matched,
        "max_q_out_diff": max_q_diff,
        "snr_lut_ok": snr_lut_ok,
        "snr_clean_est": clean_snr_seen,
        "snr_0db_est": snr0_snrs,
        "ctrl_ack_ok": ctrl_ack_ok,
        "asset_cal_ok": asset_cal_ok,
        "asset_cal_static_fp": static_fp,
        "asset_cal_post_fp": post_cal_fp,
        "asset_cal_post_tp": post_cal_tp,
        "asset_cal_alpha": cal_info.get("alpha"),
        "passed": ok,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
