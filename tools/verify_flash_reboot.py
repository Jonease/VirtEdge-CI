#!/usr/bin/env python3
"""Renode 硬件就绪专项验证（约 6 秒）：

1. Flash Sector 11 (0x080E0000) 跨 CPU 复位掉电持久化验证（基于 VE_SKIP_SELFTEST=ON 流式镜像）：
   - 冷启动确认 persist_loaded=false, persist_seq=0, rx_buf=4096；
   - 下发 SET_CAL + SET_DEBOUNCE(2/3) + FLASH_SAVE，验证磨损均衡追加写入（persist_seq: 1 -> 2）；
   - 通过 Renode monitor 对 STM32F407VG 执行 CPU/NVIC/USART2 复位（保留 Flash Sector 11）；
   - 验证重启后自动恢复 persist_loaded=true, persist_seq=2, thr_mode=3, alpha=2.75, db_m=2, db_k=3；
   - 下发 CAL_RESET 擦除 Sector 11 后再次复位，确认回到干净默认态（persist_loaded=false, persist_seq=0）。

2. 真板 168 MHz PLL 镜像启动验证（基于 -DVE_SKIP_SELFTEST=ON -DVE_HW_PLL_168MHZ=ON）：
   - 验证 RCC PLL 锁相切换成功（pll_168m=true, apb1_hz=42000000, rc=[0,0]）并顺利进入 stream_ready。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "host"))
import bridge    # noqa: E402
import protocol  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _mon_exec(port: int, cmds: list[str], wait_for: bytes = b"Starting emulation", timeout: float = 10.0) -> None:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as m:
        m.settimeout(0.4)
        buf = b""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            try:
                chunk = m.recv(4096)
                if not chunk:
                    break
                rep = bridge._telnet_reply(chunk)
                if rep:
                    m.sendall(rep)
                buf += chunk
                if b"(virtedge)" in buf or b"(monitor)" in buf:
                    break
            except socket.timeout:
                if buf:
                    break
        payload = "".join(c + "\r\n" for c in cmds).encode("utf-8")
        m.sendall(payload)
        resp = b""
        t1 = time.monotonic()
        while time.monotonic() - t1 < timeout:
            try:
                chunk = m.recv(4096)
                if not chunk:
                    break
                rep = bridge._telnet_reply(chunk)
                if rep:
                    m.sendall(rep)
                resp += chunk
                if wait_for in resp:
                    return
            except socket.timeout:
                continue
        raise TimeoutError(f"Renode monitor did not emit {wait_for!r}; got tail: {resp[-200:]!r}")


class UartLineReader:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buf = b""

    def read_json_lines(self, count: int, timeout: float = 15.0) -> list[dict]:
        self.sock.settimeout(timeout)
        out: list[dict] = []
        deadline = time.monotonic() + timeout
        while len(out) < count and time.monotonic() < deadline:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self._buf += chunk
            while b"\n" in self._buf:
                raw, self._buf = self._buf.split(b"\n", 1)
                text = raw.decode("utf-8", errors="replace").strip("\r\n\x00 ")
                if text.startswith("{"):
                    out.append(json.loads(text))
                    if len(out) >= count:
                        break
        return out


def verify_flash_reboot(renode_bin: pathlib.Path, stream_elf: pathlib.Path) -> dict:
    mon_port = _free_port()
    uart_port = _free_port()
    resc = ROOT / "renode" / "virtedge.resc"
    proc = subprocess.Popen(
        [
            str(renode_bin), "--disable-xwt", f"--port={mon_port}",
            "-e", f"$elf=@{stream_elf.resolve()}; $uart_port={uart_port}; include @{resc.resolve()}",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        sock = bridge.connect_uart("127.0.0.1", uart_port, timeout=20.0)
        reader = UartLineReader(sock)
        _mon_exec(mon_port, ["start"])
        boot1, ready1 = reader.read_json_lines(2)

        # 写入校准 + 2/3 防抖 + 显式追加保存（验证 wear-leveling seq: 1 -> 2）
        sock.sendall(protocol.pack_mcu_cmd_json(1, {
            "op": "set_cal", "alpha": 2.75, "s0": 3.4, "iqr": 0.35, "target_mode": "asset_snr",
        }))
        sock.sendall(protocol.pack_mcu_cmd_json(2, {"op": "set_debounce", "m": 2, "k": 3, "cal_mute": True}))
        sock.sendall(protocol.pack_mcu_cmd_json(3, {"op": "flash_save"}))
        ack1, ack2, ack3 = reader.read_json_lines(3)

        # 模拟硬件冷复位（复位 CPU/NVIC/USART2，保留 Flash Sector 11 内容）
        _mon_exec(mon_port, [
            "pause",
            "sysbus.cpu Reset",
            "sysbus.nvic Reset",
            "sysbus.usart2 Reset",
            "sysbus.cpu VectorTableOffset 0x08000000",
            "sysbus.cpu SP `sysbus ReadDoubleWord 0x08000000`",
            "sysbus.cpu PC `sysbus ReadDoubleWord 0x08000004`",
            "start",
        ])
        boot2, ready2 = reader.read_json_lines(2)
        sock.sendall(protocol.pack_mcu_cmd_json(4, {"op": "get_state"}))
        (state2,) = reader.read_json_lines(1)

        # 擦除 Sector 11 并再次复位，确认恢复默认未校准状态
        sock.sendall(protocol.pack_mcu_cmd_json(5, {"op": "cal_reset"}))
        (ack_rst,) = reader.read_json_lines(1)
        _mon_exec(mon_port, [
            "pause",
            "sysbus.cpu Reset",
            "sysbus.nvic Reset",
            "sysbus.usart2 Reset",
            "sysbus.cpu VectorTableOffset 0x08000000",
            "sysbus.cpu SP `sysbus ReadDoubleWord 0x08000000`",
            "sysbus.cpu PC `sysbus ReadDoubleWord 0x08000004`",
            "start",
        ])
        boot3, _ready3 = reader.read_json_lines(2)
        sock.close()

        ok = (
            boot1.get("boot") is True
            and boot1.get("rx_buf") == 4096
            and boot1.get("persist_loaded") is False
            and boot1.get("persist_seq") == 0
            and ready1.get("stream_ready") is True
            and ack1.get("ok") is True and ack1.get("persist_seq") == 1
            and ack2.get("ok") is True and ack2.get("db_m") == 2 and ack2.get("db_k") == 3
            and ack3.get("ok") is True and ack3.get("persist_seq") == 2
            and boot2.get("persist_loaded") is True
            and boot2.get("persist_seq") == 2
            and boot2.get("thr_mode") == protocol.THR_MODE_ASSET_SNR
            and ready2.get("stream_ready") is True
            and state2.get("cal") == 2
            and abs(float(state2.get("alpha", 0.0)) - 2.75) < 1e-4
            and state2.get("db_m") == 2 and state2.get("db_k") == 3
            and state2.get("rx_ovr") == 0
            and ack_rst.get("ok") is True and ack_rst.get("persist_seq") == 0
            and boot3.get("persist_loaded") is False
            and boot3.get("persist_seq") == 0
            and boot3.get("thr_mode") == protocol.THR_MODE_SNR_LUT
        )
        return {
            "passed": ok,
            "boot1_persist_seq": boot1.get("persist_seq"),
            "saved_persist_seq": ack3.get("persist_seq"),
            "boot2_persist_loaded": boot2.get("persist_loaded"),
            "boot2_persist_seq": boot2.get("persist_seq"),
            "restored_alpha": state2.get("alpha"),
            "restored_debounce": [state2.get("db_m"), state2.get("db_k")],
            "boot3_clean_after_erase": (boot3.get("persist_loaded") is False and boot3.get("persist_seq") == 0),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def verify_hw_pll_boot(renode_bin: pathlib.Path, hw_pll_elf: pathlib.Path) -> dict:
    mon_port = _free_port()
    uart_port = _free_port()
    resc = ROOT / "renode" / "virtedge.resc"
    proc = subprocess.Popen(
        [
            str(renode_bin), "--disable-xwt", f"--port={mon_port}",
            "-e", f"$elf=@{hw_pll_elf.resolve()}; $uart_port={uart_port}; include @{resc.resolve()}",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        sock = bridge.connect_uart("127.0.0.1", uart_port, timeout=20.0)
        reader = UartLineReader(sock)
        _mon_exec(mon_port, ["start"])
        boot, ready = reader.read_json_lines(2)
        sock.sendall(protocol.pack_mcu_cmd_json(10, {"op": "get_state"}))
        (ack,) = reader.read_json_lines(1)
        sock.close()
        stack_peak = int(ack.get("stack_peak", 0))
        ok = (
            boot.get("boot") is True
            and boot.get("rc") == [0, 0]
            and boot.get("pll_168m") is True
            and boot.get("iwdg") is True
            and isinstance(boot.get("rst"), str) and len(boot["rst"]) > 0
            and boot.get("apb1_hz") == 42_000_000
            and boot.get("rx_buf") == 4096
            and ready.get("stream_ready") is True
            and ack.get("ok") is True
            and 0 < stack_peak <= 6144
        )
        return {
            "passed": ok,
            "pll_168m": boot.get("pll_168m"),
            "iwdg": boot.get("iwdg"),
            "rst": boot.get("rst"),
            "apb1_hz": boot.get("apb1_hz"),
            "rx_buf": boot.get("rx_buf"),
            "stack_peak_bytes": stack_peak,
            "rc": boot.get("rc"),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--renode", type=pathlib.Path, default=pathlib.Path.home() / "renode" / "renode")
    ap.add_argument("--stream-elf", type=pathlib.Path, default=ROOT / "firmware" / "build_stream" / "virtedge.elf")
    ap.add_argument("--hw-pll-elf", type=pathlib.Path, default=ROOT / "firmware" / "build_hw_pll" / "virtedge.elf")
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()

    flash_res = verify_flash_reboot(args.renode, args.stream_elf)
    pll_res = verify_hw_pll_boot(args.renode, args.hw_pll_elf)
    result = {
        "flash_reboot": flash_res,
        "hw_pll_boot": pll_res,
        "passed": bool(flash_res["passed"] and pll_res["passed"]),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
