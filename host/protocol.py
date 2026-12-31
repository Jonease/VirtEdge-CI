"""VirtEdge-CI UART RX 二进制帧协议（与 firmware/src/main.cc 逐字节对齐）。

支持两种固定长度、带 CRC-16/CCITT-FALSE 校验的二进制帧：

1. 振动数据帧（2058 字节，小端序）：
   [0..1]     magic   = b'VE' (0x56, 0x45)
   [2..5]     seq     = uint32
   [6]        label   = uint8 (0=正常, 1=故障, 255=未知)
   [7]        sc      = uint8 (场景/工况标签)
   [8..2055]  samples = 1024 * int16 (ADC 读数，1 LSB = 1/2048 g)
   [2056..2057] crc16 = uint16 CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) over [0..2055]

2. 自适应阈值控制帧（24 字节，小端序）：
   [0..1]     magic     = b'VC' (0x56, 0x43)
   [2..5]     seq       = uint32 (命令序号)
   [6]        op        = uint8  (1=SET_MODE, 2=CAL_START, 3=CAL_RESET, 4=GET_STATE)
   [7]        flags     = uint8  (SET_MODE: 0..3 阈值模式; CAL_START: 0=保持LUT选择, 1=ASSET, 2=ASSET_SNR)
   [8..9]     param_u16 = uint16 (CAL_START: 采集窗口数, 0 表示默认 32)
   [10..13]   param_f0  = float32 (CAL_START: IQR 系数 k, <=0 表示默认 6.0)
   [14..17]   param_f1  = float32 (CAL_START: 最小相对展宽, <=0 表示默认 0.10)
   [18..21]   param_f2  = float32 (CAL_START: 最小绝对展宽, <=0 表示默认 0.02)
   [22..23]   crc16     = uint16 CRC-16/CCITT-FALSE over [0..21]
"""
from __future__ import annotations

import struct
from typing import Sequence

MAGIC = b"VE"
N_SAMPLES = 1024
HDR_FMT = "<2sIBB"
HDR_LEN = struct.calcsize(HDR_FMT)  # 8
PAYLOAD_FMT = f"<{N_SAMPLES}h"
PAYLOAD_LEN = struct.calcsize(PAYLOAD_FMT)  # 2048
CRC_LEN = 2
FRAME_LEN = HDR_LEN + PAYLOAD_LEN + CRC_LEN  # 2058

CTRL_MAGIC = b"VC"
CTRL_BODY_FMT = "<2sIBBHfff"
CTRL_BODY_LEN = struct.calcsize(CTRL_BODY_FMT)  # 22
CTRL_FRAME_LEN = CTRL_BODY_LEN + CRC_LEN        # 24

OP_SET_MODE = 1
OP_CAL_START = 2
OP_CAL_RESET = 3
OP_GET_STATE = 4
OP_SET_DEBOUNCE = 5
OP_SET_CAL = 6
OP_FLASH_SAVE = 7
OP_FLASH_ERASE = 8

THR_MODE_STATIC = 0
THR_MODE_SNR_LUT = 1
THR_MODE_ASSET = 2
THR_MODE_ASSET_SNR = 3

CAL_TARGET_KEEP = 0
CAL_TARGET_ASSET = 1
CAL_TARGET_ASSET_SNR = 2

OP_NAMES = {
    OP_SET_MODE: "set_mode",
    OP_CAL_START: "cal_start",
    OP_CAL_RESET: "cal_reset",
    OP_GET_STATE: "get_state",
    OP_SET_DEBOUNCE: "set_debounce",
    OP_SET_CAL: "set_cal",
    OP_FLASH_SAVE: "flash_save",
    OP_FLASH_ERASE: "flash_erase",
}
NAME_TO_OP = {v: k for k, v in OP_NAMES.items()}

THR_MODE_NAMES = {
    THR_MODE_STATIC: "static",
    THR_MODE_SNR_LUT: "snr_lut",
    THR_MODE_ASSET: "asset",
    THR_MODE_ASSET_SNR: "asset_snr",
}
NAME_TO_THR_MODE = {v: k for k, v in THR_MODE_NAMES.items()}

CAL_TARGET_NAMES = {
    "keep": CAL_TARGET_KEEP,
    "asset": CAL_TARGET_ASSET,
    "asset_snr": CAL_TARGET_ASSET_SNR,
}


def _build_crc16_table() -> tuple[int, ...]:
    tbl = []
    for byte in range(256):
        c = byte << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if (c & 0x8000) else ((c << 1) & 0xFFFF)
        tbl.append(c)
    return tuple(tbl)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes | bytearray | memoryview) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, 无反转无异或（256 项查表）。"""
    crc = 0xFFFF
    tbl = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ tbl[((crc >> 8) ^ b) & 0xFF]
    return crc


def pack_frame(seq: int, samples: Sequence[int], label: int = 255, sc: int = 0) -> bytes:
    if len(samples) != N_SAMPLES:
        raise ValueError(f"expected {N_SAMPLES} samples, got {len(samples)}")
    clamped = [max(-32768, min(32767, int(v))) for v in samples]
    body = struct.pack(HDR_FMT, MAGIC, seq & 0xFFFFFFFF, label & 0xFF, sc & 0xFF) + struct.pack(PAYLOAD_FMT, *clamped)
    crc = crc16_ccitt(body)
    return body + struct.pack("<H", crc)


def unpack_frame(frame: bytes) -> dict:
    if len(frame) != FRAME_LEN:
        raise ValueError(f"expected {FRAME_LEN} bytes, got {len(frame)}")
    magic, seq, label, sc = struct.unpack_from(HDR_FMT, frame, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    got_crc = struct.unpack_from("<H", frame, HDR_LEN + PAYLOAD_LEN)[0]
    exp_crc = crc16_ccitt(frame[: HDR_LEN + PAYLOAD_LEN])
    if got_crc != exp_crc:
        raise ValueError(f"crc mismatch: got 0x{got_crc:04x}, expected 0x{exp_crc:04x}")
    samples = list(struct.unpack_from(PAYLOAD_FMT, frame, HDR_LEN))
    return {"seq": seq, "label": label, "sc": sc, "samples": samples, "crc16": got_crc}


def pack_ctrl_frame(
    seq: int,
    op: int,
    flags: int = 0,
    param_u16: int = 0,
    param_f0: float = 0.0,
    param_f1: float = 0.0,
    param_f2: float = 0.0,
) -> bytes:
    body = struct.pack(
        CTRL_BODY_FMT,
        CTRL_MAGIC,
        seq & 0xFFFFFFFF,
        op & 0xFF,
        flags & 0xFF,
        param_u16 & 0xFFFF,
        float(param_f0),
        float(param_f1),
        float(param_f2),
    )
    crc = crc16_ccitt(body)
    return body + struct.pack("<H", crc)


def unpack_ctrl_frame(frame: bytes) -> dict:
    if len(frame) != CTRL_FRAME_LEN:
        raise ValueError(f"expected {CTRL_FRAME_LEN} bytes, got {len(frame)}")
    magic, seq, op, flags, param_u16, f0, f1, f2 = struct.unpack_from(CTRL_BODY_FMT, frame, 0)
    if magic != CTRL_MAGIC:
        raise ValueError(f"bad ctrl magic: {magic!r}")
    got_crc = struct.unpack_from("<H", frame, CTRL_BODY_LEN)[0]
    exp_crc = crc16_ccitt(frame[:CTRL_BODY_LEN])
    if got_crc != exp_crc:
        raise ValueError(f"ctrl crc mismatch: got 0x{got_crc:04x}, expected 0x{exp_crc:04x}")
    return {
        "seq": seq,
        "op": op,
        "flags": flags,
        "param_u16": param_u16,
        "param_f0": f0,
        "param_f1": f1,
        "param_f2": f2,
        "crc16": got_crc,
    }


def _parse_cal_target(raw_target) -> int:
    if isinstance(raw_target, str) and raw_target in CAL_TARGET_NAMES:
        return CAL_TARGET_NAMES[raw_target]
    if isinstance(raw_target, int) and not isinstance(raw_target, bool):
        return raw_target
    raise ValueError(f"invalid target_mode: {raw_target!r}")


def pack_mcu_cmd_json(seq: int, cmd: dict) -> bytes:
    """将看板/MQTT 上层 JSON 控制命令编码为 24 字节 'VC' 二进制控制帧。"""
    raw_op = cmd.get("op")
    if isinstance(raw_op, int) and not isinstance(raw_op, bool):
        op = raw_op
    elif isinstance(raw_op, str) and raw_op in NAME_TO_OP:
        op = NAME_TO_OP[raw_op]
    else:
        raise ValueError(f"unsupported mcu_cmd op: {raw_op!r}")

    cmd_seq = int(cmd.get("seq", seq))
    if op == OP_SET_MODE:
        raw_mode = cmd.get("mode", cmd.get("flags"))
        if isinstance(raw_mode, str) and raw_mode in NAME_TO_THR_MODE:
            flags = NAME_TO_THR_MODE[raw_mode]
        elif isinstance(raw_mode, int) and not isinstance(raw_mode, bool):
            flags = raw_mode
        else:
            raise ValueError(f"invalid mode: {raw_mode!r}")
        return pack_ctrl_frame(cmd_seq, op, flags=flags)

    if op == OP_CAL_START:
        flags = _parse_cal_target(cmd.get("target_mode", "keep"))
        samples = int(cmd.get("samples", 0))
        k = float(cmd.get("k", 0.0))
        min_rel = float(cmd.get("min_rel_spread", 0.0))
        min_abs = float(cmd.get("min_abs_spread", 0.0))
        return pack_ctrl_frame(cmd_seq, op, flags=flags, param_u16=samples,
                               param_f0=k, param_f1=min_rel, param_f2=min_abs)

    if op == OP_SET_DEBOUNCE:
        m = int(cmd.get("m", 1))
        k = int(cmd.get("k", 1))
        if not (0 <= m <= 255 and 0 <= k <= 255):
            raise ValueError(f"invalid debounce m={m}, k={k}")
        cal_mute = bool(cmd.get("cal_mute", True))
        return pack_ctrl_frame(cmd_seq, op, flags=(1 if cal_mute else 0), param_u16=((k << 8) | m))

    if op == OP_SET_CAL:
        flags = _parse_cal_target(cmd.get("target_mode", "asset_snr"))
        alpha = float(cmd["alpha"])
        s0 = float(cmd.get("s0", 0.0))
        iqr = float(cmd.get("iqr", 0.0))
        return pack_ctrl_frame(cmd_seq, op, flags=flags, param_f0=alpha, param_f1=s0, param_f2=iqr)

    if op in (OP_CAL_RESET, OP_GET_STATE, OP_FLASH_SAVE, OP_FLASH_ERASE):
        return pack_ctrl_frame(cmd_seq, op)

    raise ValueError(f"unknown op code: {op}")
