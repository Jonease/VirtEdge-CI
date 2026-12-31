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

    # asset_shift 缩放与 int16 边界保护
    assert streamer.apply_asset_shift(normal[0], 1.0) == normal[0]
    shifted = streamer.apply_asset_shift([100, -200, 20000, -20000], 2.5)
    assert shifted == [250, -500, 32767, -32768]


def test_ctrl_frame_pack_unpack_and_mcu_cmd_json():
    frame = protocol.pack_ctrl_frame(
        seq=42, op=protocol.OP_CAL_START, flags=protocol.CAL_TARGET_ASSET_SNR,
        param_u16=20, param_f0=6.0, param_f1=0.10, param_f2=0.02,
    )
    assert len(frame) == protocol.CTRL_FRAME_LEN == 24
    assert frame[:2] == b"VC"
    parsed = protocol.unpack_ctrl_frame(frame)
    assert parsed["seq"] == 42
    assert parsed["op"] == protocol.OP_CAL_START
    assert parsed["flags"] == protocol.CAL_TARGET_ASSET_SNR
    assert parsed["param_u16"] == 20
    assert parsed["param_f0"] == pytest.approx(6.0)
    assert parsed["param_f1"] == pytest.approx(0.10)
    assert parsed["param_f2"] == pytest.approx(0.02)

    bad_crc = bytearray(frame)
    bad_crc[10] ^= 0xFF
    with pytest.raises(ValueError, match="ctrl crc mismatch"):
        protocol.unpack_ctrl_frame(bytes(bad_crc))

    bad_magic = bytearray(frame)
    bad_magic[1] = ord("E")
    with pytest.raises(ValueError, match="bad ctrl magic"):
        protocol.unpack_ctrl_frame(bytes(bad_magic))

    # JSON 命令编码
    f_mode = protocol.pack_mcu_cmd_json(7, {"op": "set_mode", "mode": "static"})
    assert protocol.unpack_ctrl_frame(f_mode)["flags"] == protocol.THR_MODE_STATIC
    f_cal = protocol.pack_mcu_cmd_json(8, {"op": "cal_start", "samples": 16, "target_mode": "asset"})
    p_cal = protocol.unpack_ctrl_frame(f_cal)
    assert p_cal["op"] == protocol.OP_CAL_START and p_cal["param_u16"] == 16 and p_cal["flags"] == protocol.CAL_TARGET_ASSET
    f_rst = protocol.pack_mcu_cmd_json(9, {"op": "cal_reset"})
    assert protocol.unpack_ctrl_frame(f_rst)["op"] == protocol.OP_CAL_RESET

    f_db = protocol.pack_mcu_cmd_json(11, {"op": "set_debounce", "m": 2, "k": 3, "cal_mute": True})
    p_db = protocol.unpack_ctrl_frame(f_db)
    assert p_db["op"] == protocol.OP_SET_DEBOUNCE
    assert p_db["flags"] == 1
    assert (p_db["param_u16"] & 0xFF) == 2 and ((p_db["param_u16"] >> 8) & 0xFF) == 3

    f_set = protocol.pack_mcu_cmd_json(12, {"op": "set_cal", "alpha": 2.4, "s0": 3.1, "iqr": 0.45, "target_mode": "asset_snr"})
    p_set = protocol.unpack_ctrl_frame(f_set)
    assert p_set["op"] == protocol.OP_SET_CAL
    assert p_set["flags"] == protocol.CAL_TARGET_ASSET_SNR
    assert p_set["param_f0"] == pytest.approx(2.4)
    assert p_set["param_f1"] == pytest.approx(3.1)
    assert p_set["param_f2"] == pytest.approx(0.45)

    assert streamer.SNR_TO_SC[-6] == 5

    f_fsave = protocol.pack_mcu_cmd_json(13, {"op": "flash_save"})
    assert protocol.unpack_ctrl_frame(f_fsave)["op"] == protocol.OP_FLASH_SAVE
    f_ferase = protocol.pack_mcu_cmd_json(14, {"op": "flash_erase"})
    assert protocol.unpack_ctrl_frame(f_ferase)["op"] == protocol.OP_FLASH_ERASE

    with pytest.raises(ValueError, match="unsupported mcu_cmd op"):
        protocol.pack_mcu_cmd_json(10, {"op": "drop_table"})


def test_bridge_classifies_ctrl_ack_and_cal_done():
    assert bridge.classify({
        "ctrl_ack": True, "seq": 1, "op": 2, "ok": True, "mode": 3, "cal": 1,
    }) == "ctrl_ack"
    assert bridge.classify({
        "ctrl_ack": True, "seq": 1, "op": 2, "ok": "yes", "mode": 3, "cal": 1,
    }) is None
    assert bridge.classify({
        "cal_done": True, "seq": 1008, "mode": 3, "cal_n": 8, "alpha": 2.45,
    }) == "cal_done"
    assert bridge.classify({"cal_done": True, "seq": 1008}) is None
    assert bridge.classify({"stream": True, "seq": 0, "error": "timeout", "got": 40, "exp": 2058}) == "stream_error"

