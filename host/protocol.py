"""VirtEdge-CI UART RX 二进制帧协议（与 firmware/src/main.cc 逐字节对齐）。

帧格式（2058 字节，小端序）：
  [0..1]     magic   = b'VE' (0x56, 0x45)
  [2..5]     seq     = uint32
  [6]        label   = uint8 (0=正常, 1=故障, 255=未知)
  [7]        sc      = uint8 (场景/工况标签)
  [8..2055]  samples = 1024 * int16 (ADC 读数，1 LSB = 1/2048 g)
  [2056..2057] crc16 = uint16 CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) over [0..2055]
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


def crc16_ccitt(data: bytes | bytearray | memoryview) -> int:
    """CRC-16/CCITT-FALSE: poly=0x1021, init=0xFFFF, 无反转无异或。"""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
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
