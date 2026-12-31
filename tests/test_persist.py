"""固件 Flash Sector 11 掉电持久化（firmware/src/persist.c）宿主 C 单元测试。

直接用 gcc -Wall -Wextra -Werror 编译真实固件 C 代码（-DVE_PERSIST_HOST_MOCK），
并以遵循真实 NOR Flash 物理特性（仅允许 1->0 编程，0->1 必须整扇区擦除）的模拟后端验证：
1. 空白 0xFF（真板擦除态）与全 0x00（Renode 初始态）安全返回未加载；
2. 首次写入全 0x00 区域自动擦除扇区并写入 slot 0；
3. 扇区内追加写入（wear-leveling）不触发多余擦除；
4. 写半截掉电撕裂（torn-write）自动 CRC 拦截并回退到上一个完整代次 seq - 1，下次写入自动跳过损坏槽；
5. 扇区写满后整扇区擦除回绕到 slot 0 并保持单调 seq 递增；
6. 字段越界/NaN/CRC 篡改校验拦截与整扇区擦除复位。
"""
from __future__ import annotations

import ctypes
import math
import pathlib
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
import threshold as TH  # noqa: E402


ERASE_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
PROG_WORD_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32)


class VeThresholdConfigC(ctypes.Structure):
    _fields_ = [
        ("static_thr", ctypes.c_float),
        ("ref_noise_band_log10", ctypes.c_float),
        ("lut_n", ctypes.c_uint8),
        ("lut_min_db", ctypes.POINTER(ctypes.c_float)),
        ("lut_thr", ctypes.POINTER(ctypes.c_float)),
    ]


class VeThresholdStateC(ctypes.Structure):
    _fields_ = [
        ("cfg", VeThresholdConfigC),
        ("mode", ctypes.c_uint8),
        ("cal_status", ctypes.c_uint8),
        ("cal_target", ctypes.c_uint16),
        ("cal_count", ctypes.c_uint16),
        ("cal_k", ctypes.c_float),
        ("cal_min_rel_spread", ctypes.c_float),
        ("cal_min_abs_spread", ctypes.c_float),
        ("asset_alpha", ctypes.c_float),
        ("cal_s0", ctypes.c_float),
        ("cal_iqr", ctypes.c_float),
        ("cal_tau_base", ctypes.c_float),
        ("cal_ref_thr", ctypes.c_float),
        ("cal_snr_db", ctypes.c_float),
        ("cal_ref_sum", ctypes.c_float),
        ("cal_snr_sum", ctypes.c_float),
        ("buf", ctypes.c_float * TH.CAL_MAX_SAMPLES),
        ("debounce_m", ctypes.c_uint8),
        ("debounce_k", ctypes.c_uint8),
        ("debounce_fill", ctypes.c_uint8),
        ("cal_mute", ctypes.c_uint8),
        ("debounce_mask", ctypes.c_uint16),
    ]


class VeCalPersistRecordC(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("seq", ctypes.c_uint32),
        ("version", ctypes.c_uint8),
        ("mode", ctypes.c_uint8),
        ("debounce_m", ctypes.c_uint8),
        ("debounce_k", ctypes.c_uint8),
        ("cal_mute", ctypes.c_uint8),
        ("cal_valid", ctypes.c_uint8),
        ("crc16", ctypes.c_uint16),
        ("asset_alpha", ctypes.c_float),
        ("cal_s0", ctypes.c_float),
        ("cal_iqr", ctypes.c_float),
        ("cal_snr_db", ctypes.c_float),
    ]


class VePersistBackendC(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.POINTER(ctypes.c_uint8)),
        ("size_bytes", ctypes.c_size_t),
        ("erase_sector", ERASE_CB),
        ("program_word", PROG_WORD_CB),
        ("ctx", ctypes.c_void_p),
    ]


class NorFlashMock:
    """模拟 STM32F407 NOR Flash 物理行为：擦除置 0xFF，字编程仅允许 1->0 位清零。"""

    def __init__(self, n_slots: int, init_byte: int = 0xFF):
        self.size_bytes = n_slots * ctypes.sizeof(VeCalPersistRecordC)
        self.buf = (ctypes.c_uint8 * self.size_bytes)(*([init_byte] * self.size_bytes))
        self.erase_count = 0
        self.word_writes = 0
        self.fail_after_words: int | None = None

        self._erase_cb = ERASE_CB(self._erase)
        self._prog_cb = PROG_WORD_CB(self._program_word)
        self.backend = VePersistBackendC(
            base=ctypes.cast(self.buf, ctypes.POINTER(ctypes.c_uint8)),
            size_bytes=self.size_bytes,
            erase_sector=self._erase_cb,
            program_word=self._prog_cb,
            ctx=None,
        )

    def _erase(self, _ctx) -> int:
        ctypes.memset(self.buf, 0xFF, self.size_bytes)
        self.erase_count += 1
        return 0

    def _program_word(self, _ctx, byte_offset: int, word: int) -> int:
        if byte_offset & 3 or byte_offset + 4 > self.size_bytes:
            return -1
        if self.fail_after_words is not None:
            if self.fail_after_words <= 0:
                return -1
            self.fail_after_words -= 1
        old_bytes = bytes(self.buf[byte_offset : byte_offset + 4])
        old_word = struct.unpack("<I", old_bytes)[0]
        # 真实 NOR Flash 约束：只能把 1 写成 0，不能把 0 写成 1
        if (old_word & word) != word:
            return -1
        new_bytes = struct.pack("<I", old_word & word)
        for i, b in enumerate(new_bytes):
            self.buf[byte_offset + i] = b
        self.word_writes += 1
        return 0


@pytest.fixture(scope="module")
def persist_lib(tmp_path_factory):
    if shutil.which("gcc") is None:
        pytest.skip("host gcc not available")
    out_dir = tmp_path_factory.mktemp("ve_persist")
    so_path = out_dir / "libve_persist.so"
    subprocess.run(
        [
            "gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DVE_PERSIST_HOST_MOCK", "-DVE_THRESHOLD_NO_MODEL_CONFIG",
            "-iquote", str(ROOT / "firmware" / "src"),
            str(ROOT / "firmware" / "src" / "persist.c"),
            str(ROOT / "firmware" / "src" / "threshold.c"),
            "-lm", "-o", str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.ve_thr_init.argtypes = [ctypes.POINTER(VeThresholdStateC), ctypes.POINTER(VeThresholdConfigC), ctypes.c_int]
    lib.ve_thr_set_mode.argtypes = [ctypes.POINTER(VeThresholdStateC), ctypes.c_int]
    lib.ve_thr_set_mode.restype = ctypes.c_int
    lib.ve_thr_set_debounce.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.c_uint8, ctypes.c_uint8, ctypes.c_bool,
    ]
    lib.ve_thr_set_debounce.restype = ctypes.c_int
    lib.ve_thr_set_cal.argtypes = [
        ctypes.POINTER(VeThresholdStateC), ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.ve_thr_set_cal.restype = ctypes.c_int

    lib.ve_persist_record_crc16.argtypes = [ctypes.POINTER(VeCalPersistRecordC)]
    lib.ve_persist_record_crc16.restype = ctypes.c_uint16
    lib.ve_persist_record_valid.argtypes = [ctypes.POINTER(VeCalPersistRecordC)]
    lib.ve_persist_record_valid.restype = ctypes.c_bool
    lib.ve_persist_apply_to_state.argtypes = [ctypes.POINTER(VeCalPersistRecordC), ctypes.POINTER(VeThresholdStateC)]
    lib.ve_persist_apply_to_state.restype = ctypes.c_int
    lib.ve_persist_load_backend.argtypes = [
        ctypes.POINTER(VePersistBackendC), ctypes.POINTER(VeCalPersistRecordC), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ve_persist_load_backend.restype = ctypes.c_bool
    lib.ve_persist_save_backend.argtypes = [
        ctypes.POINTER(VePersistBackendC), ctypes.POINTER(VeThresholdStateC), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ve_persist_save_backend.restype = ctypes.c_int
    lib.ve_persist_erase_backend.argtypes = [ctypes.POINTER(VePersistBackendC)]
    lib.ve_persist_erase_backend.restype = ctypes.c_int
    return lib


def _make_state(lib):
    min_dbs = (ctypes.c_float * 2)(8.0, -100.0)
    thrs = (ctypes.c_float * 2)(3.1, 4.2)
    cfg = VeThresholdConfigC(3.1, 1.1, 2, min_dbs, thrs)
    st = VeThresholdStateC()
    lib.ve_thr_init(ctypes.byref(st), ctypes.byref(cfg), TH.THR_MODE_SNR_LUT)
    return st, cfg, min_dbs, thrs


def test_persist_record_size_and_blank_flash(persist_lib):
    assert ctypes.sizeof(VeCalPersistRecordC) == 32

    for init_byte in (0xFF, 0x00):
        flash = NorFlashMock(n_slots=8, init_byte=init_byte)
        rec = VeCalPersistRecordC()
        slot = ctypes.c_uint32(99)
        assert persist_lib.ve_persist_load_backend(
            ctypes.byref(flash.backend), ctypes.byref(rec), ctypes.byref(slot)
        ) is False


def test_persist_save_load_wear_leveling_and_zero_init_flash(persist_lib):
    # Renode 初始 Flash 全 0x00：首次保存应自动擦除 1 次并写入 slot 0
    flash = NorFlashMock(n_slots=8, init_byte=0x00)
    st, *_refs = _make_state(persist_lib)
    assert persist_lib.ve_thr_set_debounce(ctypes.byref(st), 2, 3, True) == 0
    assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 2.75, 3.4, 0.35, TH.CAL_TARGET_ASSET_SNR) == 0
    st.cal_snr_db = 14.25

    seq_out = ctypes.c_uint32(0)
    assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
    assert seq_out.value == 1
    assert flash.erase_count == 1

    # 连续追加 3 次保存：依次写 slot 1, 2, 3，不额外擦除扇区
    for expected_seq, alpha in [(2, 2.90), (3, 3.15), (4, 3.40)]:
        assert persist_lib.ve_thr_set_cal(ctypes.byref(st), alpha, 4.1, 0.25, TH.CAL_TARGET_ASSET) == 0
        assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
        assert seq_out.value == expected_seq
    assert flash.erase_count == 1  # wear-leveling：0 次额外擦除

    # 模拟冷重启：新建空白状态并从 Flash 加载最新记录
    rec = VeCalPersistRecordC()
    slot = ctypes.c_uint32(0)
    assert persist_lib.ve_persist_load_backend(ctypes.byref(flash.backend), ctypes.byref(rec), ctypes.byref(slot)) is True
    assert slot.value == 3
    assert rec.seq == 4
    assert rec.mode == TH.THR_MODE_ASSET
    assert rec.debounce_m == 2 and rec.debounce_k == 3 and rec.cal_mute == 1 and rec.cal_valid == 1
    assert rec.asset_alpha == pytest.approx(3.40)

    fresh_st, *_refs2 = _make_state(persist_lib)
    assert persist_lib.ve_persist_apply_to_state(ctypes.byref(rec), ctypes.byref(fresh_st)) == 0
    assert fresh_st.mode == TH.THR_MODE_ASSET
    assert fresh_st.cal_status == TH.CAL_READY
    assert fresh_st.debounce_m == 2 and fresh_st.debounce_k == 3 and fresh_st.cal_mute == 1
    assert fresh_st.asset_alpha == pytest.approx(3.40)
    assert fresh_st.cal_s0 == pytest.approx(4.1)
    assert fresh_st.cal_iqr == pytest.approx(0.25)


def test_persist_torn_write_rolls_back_to_prev_seq_and_recovers(persist_lib):
    flash = NorFlashMock(n_slots=8, init_byte=0xFF)
    st, *_refs = _make_state(persist_lib)
    assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 2.25, 2.5, 0.2, TH.CAL_TARGET_ASSET_SNR) == 0

    seq_out = ctypes.c_uint32(0)
    assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
    assert seq_out.value == 1 and flash.erase_count == 0

    # 模拟写 slot 1 时写完前 3 个 word 后突然掉电（torn-write）
    assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 9.99, 8.8, 0.5, TH.CAL_TARGET_ASSET_SNR) == 0
    flash.fail_after_words = 3
    rc = persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out))
    assert rc == -3
    flash.fail_after_words = None

    # 上电扫描必须丢弃撕裂的 slot 1，精准回退到 slot 0 (seq=1, alpha=2.25)
    rec = VeCalPersistRecordC()
    slot = ctypes.c_uint32(99)
    assert persist_lib.ve_persist_load_backend(ctypes.byref(flash.backend), ctypes.byref(rec), ctypes.byref(slot)) is True
    assert slot.value == 0
    assert rec.seq == 1
    assert rec.asset_alpha == pytest.approx(2.25)

    # 下一次正常保存应跳过已脏的 slot 1，直接追加写入 slot 2 (seq=2) 且无需整扇区擦除
    assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 3.75, 3.0, 0.3, TH.CAL_TARGET_ASSET_SNR) == 0
    assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
    assert seq_out.value == 2
    assert flash.erase_count == 0
    assert persist_lib.ve_persist_load_backend(ctypes.byref(flash.backend), ctypes.byref(rec), ctypes.byref(slot)) is True
    assert slot.value == 2
    assert rec.asset_alpha == pytest.approx(3.75)


def test_persist_sector_wraparound_erase_and_validation(persist_lib):
    # 仅 4 槽的小扇区：写满 4 次零擦除，第 5 次自动擦除并回绕到 slot 0（seq 保持递增到 5）
    flash = NorFlashMock(n_slots=4, init_byte=0xFF)
    st, *_refs = _make_state(persist_lib)
    seq_out = ctypes.c_uint32(0)

    for i in range(1, 5):
        assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 1.0 + 0.5 * i, 1.0, 0.1, TH.CAL_TARGET_ASSET_SNR) == 0
        assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
        assert seq_out.value == i
    assert flash.erase_count == 0

    assert persist_lib.ve_thr_set_cal(ctypes.byref(st), 5.5, 2.0, 0.2, TH.CAL_TARGET_ASSET_SNR) == 0
    assert persist_lib.ve_persist_save_backend(ctypes.byref(flash.backend), ctypes.byref(st), ctypes.byref(seq_out)) == 0
    assert seq_out.value == 5
    assert flash.erase_count == 1

    rec = VeCalPersistRecordC()
    slot = ctypes.c_uint32(99)
    assert persist_lib.ve_persist_load_backend(ctypes.byref(flash.backend), ctypes.byref(rec), ctypes.byref(slot)) is True
    assert slot.value == 0
    assert rec.seq == 5
    assert rec.asset_alpha == pytest.approx(5.5)

    # 字段篡改校验拦截
    assert persist_lib.ve_persist_record_valid(ctypes.byref(rec)) is True
    rec_bad_crc = VeCalPersistRecordC.from_buffer_copy(rec)
    rec_bad_crc.crc16 ^= 0x0001
    assert persist_lib.ve_persist_record_valid(ctypes.byref(rec_bad_crc)) is False

    rec_nan = VeCalPersistRecordC.from_buffer_copy(rec)
    rec_nan.asset_alpha = math.nan
    rec_nan.crc16 = persist_lib.ve_persist_record_crc16(ctypes.byref(rec_nan))
    assert persist_lib.ve_persist_record_valid(ctypes.byref(rec_nan)) is False

    # 显式擦除清空
    assert persist_lib.ve_persist_erase_backend(ctypes.byref(flash.backend)) == 0
    assert flash.erase_count == 2
    assert persist_lib.ve_persist_load_backend(ctypes.byref(flash.backend), ctypes.byref(rec), None) is False
