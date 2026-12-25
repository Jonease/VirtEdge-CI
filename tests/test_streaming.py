"""UART RX 二进制帧协议、流式推流器与桥接流式消息分类单元测试。"""
from __future__ import annotations

import pathlib
import random
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
import bridge    # noqa: E402
import protocol  # noqa: E402
import streamer  # noqa: E402


def test_crc16_ccitt_standard_check_vector():
    # 标准 CRC-16/CCITT-FALSE 测试向量: b"123456789" -> 0x29B1
    assert protocol.crc16_ccitt(b"123456789") == 0x29B1


def test_pack_unpack_roundtrip_and_clamping():
    samples = [(-32768 if i == 0 else (32767 if i == 1 else (i - 512) * 10)) for i in range(protocol.N_SAMPLES)]
    frame = protocol.pack_frame(seq=1042, samples=samples, label=1, sc=3)
    assert len(frame) == protocol.FRAME_LEN == 2058
    assert frame[:2] == b"VE"

    parsed = protocol.unpack_frame(frame)
    assert parsed["seq"] == 1042
    assert parsed["label"] == 1
    assert parsed["sc"] == 3
    assert parsed["samples"] == samples


def test_unpack_detects_crc_corruption_and_bad_magic():
    samples = [0] * protocol.N_SAMPLES
    frame = bytearray(protocol.pack_frame(seq=7, samples=samples, label=0, sc=1))

    bad_crc = bytearray(frame)
    bad_crc[100] ^= 0x01
    with pytest.raises(ValueError, match="crc mismatch"):
        protocol.unpack_frame(bytes(bad_crc))

    bad_magic = bytearray(frame)
    bad_magic[0] = 0x00
    with pytest.raises(ValueError, match="bad magic"):
        protocol.unpack_frame(bytes(bad_magic))

    with pytest.raises(ValueError, match="expected 1024 samples"):
        protocol.pack_frame(seq=0, samples=[0] * 10)


def test_bridge_classifies_stream_lifecycle_messages():
    assert bridge.classify({"stream_ready": True, "frame_bytes": 2058}) == "stream_ready"
    assert bridge.classify({"stream_ready": True}) is None  # 缺少 frame_bytes
    assert bridge.classify({"stream": True, "seq": 1001, "error": "crc", "got": 1, "exp": 2}) == "stream_error"
    assert bridge.classify({"stream": True, "error": 123}) is None
    # 带 stream=True 的正常推理行依然归为 inference
    assert bridge.classify({
        "seq": 1001, "sc": 1, "label": 0, "score": 0.72, "anomaly": False,
        "feat_cyc": 80648, "inf_cyc": 18610, "stream": True, "q_out": [0, 1],
    }) == "inference"


def test_streamer_loads_3hp_bank_and_injects_awgn():
    normal, fault = streamer.load_3hp_clean_bank(
        ROOT / "firmware" / "model" / "test_vectors.c",
        ROOT / "training" / "artifacts" / "golden.json",
    )
    assert len(normal) == 30
    assert len(fault) == 30
    assert len(normal[0]) == protocol.N_SAMPLES

    # clean 模式不修改样本
    rng = random.Random(42)
    assert streamer.inject_awgn(normal[0], None, rng) == normal[0]

    # 0 dB 加噪后方差明显上升且所有样本保持在 int16 合法范围
    noisy = streamer.inject_awgn(normal[0], 0.0, rng)
    assert noisy != normal[0]
    assert all(-32768 <= v <= 32767 for v in noisy)

    # auto 模式按 12 正常 + 8 故障循环
    labels = [streamer.pick_label_for_step("auto", i) for i in range(25)]
    assert labels[:12] == [0] * 12
    assert labels[12:20] == [1] * 8
    assert labels[20:25] == [0] * 5
