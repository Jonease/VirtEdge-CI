#!/usr/bin/env python3
"""虚拟 MCU 双向串口 <-> MQTT 桥接。

Renode 把 USART2 暴露成 TCP 服务端（默认 3456）。本程序连接该端口：
- 上行（MCU TX -> MQTT）：逐行读取固件输出的 JSON，校验后发布到：
    virtedge/<device>/status        "online" / "offline"（retained，遗嘱消息）
    virtedge/<device>/boot          启动信息（retained）
    virtedge/<device>/inference     每个窗口的检测结果（含自测与流式）
    virtedge/<device>/summary       自测汇总（retained）
    virtedge/<device>/stream_ready  进入 UART RX 流式模式信号（retained）
    virtedge/<device>/stream_error  流式帧校验/推理错误
    virtedge/<device>/ctrl_ack      控制帧确认与当前阈值状态（retained）
    virtedge/<device>/cal_done      按设备基线校准完成事件（retained）
- 下行（MQTT -> MCU RX）：订阅
    virtedge/<device>/rx/frame      原始 2058 B 振动帧或 24 B 控制帧，直接写入 USART2 RX
    virtedge/<device>/mcu_cmd       JSON 控制指令，自动打包为 24 B 'VC' 控制帧写入 USART2 RX

CI 中可用 --exit-on-done 在收到汇总行后退出，并用 --log 保存原始串口输出。
"""
from __future__ import annotations

import argparse
import errno
import json
import os
import pathlib
import socket
import sys
import threading
import time

try:
    import termios
except ImportError:  # 非 POSIX 平台回退到可选 pyserial
    termios = None

import paho.mqtt.client as mqtt

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import protocol  # noqa: E402

INFERENCE_FIELDS = {"seq": int, "label": int, "score": (int, float), "anomaly": bool,
                    "feat_cyc": int, "inf_cyc": int, "q_out": list}
BOOT_FIELDS = {"fw": str, "n": int, "threshold": (int, float), "clk": str, "cpu_hz": int}
DONE_FIELDS = {"n": int, "tp": int, "fp": int, "tn": int, "fn": int, "inf_cyc_avg": int}
STREAM_READY_FIELDS = {"frame_bytes": int}
CTRL_ACK_FIELDS = {"seq": int, "op": int, "ok": bool, "mode": int, "cal": int}
CAL_DONE_FIELDS = {"seq": int, "mode": int, "cal_n": int, "alpha": (int, float)}


def classify(msg: dict) -> str | None:
    """返回消息类型；字段不合法时返回 None。"""
    if msg.get("boot") is True:
        kind, spec = "boot", BOOT_FIELDS
    elif msg.get("done") is True:
        if "error" in msg:
            return "summary"
        kind, spec = "summary", DONE_FIELDS
    elif msg.get("stream_ready") is True:
        kind, spec = "stream_ready", STREAM_READY_FIELDS
    elif msg.get("ctrl_ack") is True:
        kind, spec = "ctrl_ack", CTRL_ACK_FIELDS
    elif msg.get("cal_done") is True:
        kind, spec = "cal_done", CAL_DONE_FIELDS
    elif msg.get("stream") is True and "error" in msg:
        return "stream_error" if isinstance(msg["error"], str) else None
    elif "seq" in msg:
        kind, spec = "inference", INFERENCE_FIELDS
    else:
        return None
    for key, typ in spec.items():
        if key not in msg or not isinstance(msg[key], typ) or (typ is int and isinstance(msg[key], bool)):
            return None
    return kind


class SerialStream:
    """与 socket 兼容的物理串口流封装（POSIX 原生 termios 8N1 原始模式，零额外依赖；非 POSIX 可回退 pyserial）。"""

    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self._fd: int | None = None
        self._ser = None

        if termios is not None:
            baud_const = getattr(termios, f"B{baud}", None)
            if baud_const is None:
                raise ValueError(f"unsupported baud rate: {baud}")
            fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
            try:
                attrs = termios.tcgetattr(fd)
                # 原始 8N1 二进制模式：禁用回显、行缓冲、软件流控与 CR/LF 转换，确保 'VE'/'VC' 二进制帧逐字节透传
                attrs[0] &= ~(
                    termios.IGNBRK | termios.BRKINT | termios.PARMRK | termios.ISTRIP
                    | termios.INLCR | termios.IGNCR | termios.ICRNL | termios.IXON
                    | termios.IXOFF | termios.IXANY
                )
                attrs[1] &= ~termios.OPOST
                attrs[2] &= ~(termios.CSIZE | termios.PARENB | termios.CSTOPB)
                if hasattr(termios, "CRTSCTS"):
                    attrs[2] &= ~termios.CRTSCTS
                attrs[2] |= termios.CS8 | termios.CREAD | termios.CLOCAL
                attrs[3] &= ~(termios.ECHO | termios.ECHONL | termios.ICANON | termios.ISIG | termios.IEXTEN)
                attrs[4] = baud_const
                attrs[5] = baud_const
                attrs[6][termios.VMIN] = 1
                attrs[6][termios.VTIME] = 0
                termios.tcsetattr(fd, termios.TCSANOW, attrs)
                self._fd = fd
            except Exception:
                os.close(fd)
                raise
        else:
            try:
                import serial  # type: ignore
            except ImportError as exc:
                raise RuntimeError("serial support on non-POSIX requires pyserial") from exc
            self._ser = serial.Serial(port, baudrate=baud, timeout=None)

    def recv(self, size: int = 4096) -> bytes:
        if self._fd is not None:
            try:
                return os.read(self._fd, size)
            except OSError as e:
                if e.errno == errno.EIO:
                    return b""
                raise
        if self._ser is not None:
            data = self._ser.read(1)
            if not data:
                return b""
            waiting = getattr(self._ser, "in_waiting", 0)
            if waiting:
                data += self._ser.read(min(waiting, max(1, size - 1)))
            return data
        return b""

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        view = memoryview(data)
        if self._fd is not None:
            sent = 0
            while sent < len(view):
                n = os.write(self._fd, view[sent:])
                if n <= 0:
                    raise OSError("short write to serial port")
                sent += n
            return
        if self._ser is not None:
            self._ser.write(view)
            self._ser.flush()

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)
        if self._ser is not None:
            ser, self._ser = self._ser, None
            ser.close()


def connect_serial(port: str, baud: int, timeout: float) -> SerialStream:
    deadline = time.monotonic() + timeout
    while True:
        try:
            s = SerialStream(port, baud)
            print(f"[bridge] connected to serial {port} @ {baud} bps", flush=True)
            return s
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def connect_uart(host: str, port: int, timeout: float) -> socket.socket:
    deadline = time.monotonic() + timeout
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(None)
            print(f"[bridge] connected to uart {host}:{port}", flush=True)
            return s
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def lines(sock):
    buf = b""
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            if buf:
                yield buf
            return
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line


def _telnet_reply(data: bytes) -> bytes:
    """回应 Renode monitor 的最小 Telnet 选项协商（DO->WILL, WILL->DO）。"""
    reply = bytearray()
    i = 0
    while i + 2 < len(data):
        if data[i] == 0xFF:
            cmd, opt = data[i + 1], data[i + 2]
            if cmd == 0xFD:  # DO -> WILL
                reply += bytes([0xFF, 0xFB, opt])
            elif cmd == 0xFB:  # WILL -> DO
                reply += bytes([0xFF, 0xFD, opt])
            i += 3
        else:
            i += 1
    return bytes(reply)


def trigger_renode_start(spec: str, timeout: float) -> None:
    host, port_s = spec.rsplit(":", 1)
    port = int(port_s)
    deadline = time.monotonic() + timeout
    while True:
        try:
            with socket.create_connection((host, port), timeout=5) as s:
                s.settimeout(1.0)
                buf = b""
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    try:
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        rep = _telnet_reply(chunk)
                        if rep:
                            s.sendall(rep)
                        buf += chunk
                        if b"(virtedge)" in buf or b"(monitor)" in buf:
                            break
                    except socket.timeout:
                        break
                s.sendall(b"start\r\n")
                resp = b""
                t1 = time.monotonic()
                while time.monotonic() - t1 < 3.0:
                    try:
                        chunk = s.recv(4096)
                        if not chunk:
                            break
                        resp += chunk
                        if b"Starting emulation" in resp or b"(virtedge)" in resp:
                            break
                    except socket.timeout:
                        break
            print(f"[bridge] sent 'start' to renode monitor {host}:{port}", flush=True)
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def run_uart_bridge_loop(
    client,
    device: str,
    uart_host: str,
    uart_port: int,
    connect_timeout: float,
    auto_reconnect: bool,
    reconnect_delay: float,
    exit_on_done: bool,
    sock_lock: threading.Lock,
    uart_sock: list,
    stats: dict,
    log=None,
    renode_monitor: str | None = None,
    max_sessions: int | None = None,
    serial_port: str | None = None,
    baud: int = 115200,
) -> int:
    """管理 TCP/物理串口连接、JSON 校验转发与断线自动重连循环（便于单元测试 loopback TCP / pty 断链恢复）。"""
    base = f"virtedge/{device}"
    rc = 0
    attempt = 0
    while max_sessions is None or attempt < max_sessions:
        sock = None
        try:
            if serial_port:
                sock = connect_serial(serial_port, baud, connect_timeout)
            else:
                sock = connect_uart(uart_host, uart_port, connect_timeout)
            with sock_lock:
                uart_sock[0] = sock
            client.publish(f"{base}/status", "online", qos=1, retain=True)
            if attempt > 0:
                stats["reconnects"] += 1
                print(f"[bridge] uart reconnected (#{stats['reconnects']})", flush=True)
            attempt += 1
            if renode_monitor and not serial_port:
                trigger_renode_start(renode_monitor, connect_timeout)

            done_exit = False
            for raw in lines(sock):
                text = raw.decode("utf-8", errors="replace").strip("\r\n\x00 ")
                if not text:
                    continue
                if log:
                    log.write(text + "\n")
                    log.flush()
                try:
                    msg = json.loads(text)
                    kind = classify(msg) if isinstance(msg, dict) else None
                except json.JSONDecodeError:
                    kind = None
                if kind is None:
                    stats["invalid"] += 1
                    print(f"[bridge] invalid line: {text[:120]}", file=sys.stderr, flush=True)
                    continue
                stats[kind] += 1
                msg["device"] = device
                msg["ts"] = time.time()
                info = client.publish(
                    f"{base}/{kind}",
                    json.dumps(msg, separators=(",", ":")),
                    qos=1 if kind != "inference" else 0,
                    retain=kind in ("boot", "summary", "stream_ready", "ctrl_ack", "cal_done"),
                )
                if kind == "summary":
                    info.wait_for_publish(timeout=5)
                    print(f"[bridge] summary: {text}", flush=True)
                    if exit_on_done:
                        done_exit = True
                        break
                elif kind == "stream_ready":
                    info.wait_for_publish(timeout=5)
                    print(f"[bridge] MCU entered UART RX stream mode: {text}", flush=True)
                elif kind in ("ctrl_ack", "cal_done"):
                    info.wait_for_publish(timeout=5)
                    print(f"[bridge] {kind}: {text}", flush=True)

            if done_exit:
                break
            print("[bridge] uart closed", flush=True)
        except OSError as e:
            print(f"[bridge] uart error: {e}", file=sys.stderr, flush=True)
            if not auto_reconnect:
                rc = 2
                break
        finally:
            with sock_lock:
                uart_sock[0] = None
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

        if not auto_reconnect:
            break
        if max_sessions is not None and attempt >= max_sessions:
            break
        client.publish(f"{base}/stream_ready", b"", qos=1, retain=True)
        client.publish(f"{base}/status", "offline", qos=1, retain=True)
        print(f"[bridge] reconnecting uart in {reconnect_delay:.1f}s...", flush=True)
        time.sleep(max(0.01, reconnect_delay))
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uart-host", default="localhost")
    ap.add_argument("--uart-port", type=int, default=3456)
    ap.add_argument("--serial", help="可选：物理串口设备路径（如 /dev/ttyACM0 或 /dev/ttyUSB0）；设置后优先于 --uart-host/--uart-port")
    ap.add_argument("--baud", type=int, default=115200, help="物理串口波特率（默认 115200）")
    ap.add_argument("--mqtt-host", default="localhost")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--device", default="virtedge-01")
    ap.add_argument("--connect-timeout", type=float, default=60.0)
    ap.add_argument("--reconnect-delay", type=float, default=1.5, help="串口断开后的重连退避秒数")
    ap.add_argument("--no-reconnect", action="store_true", help="禁用串口断开后自动重连")
    ap.add_argument("--renode-monitor", help="可选：Renode monitor 地址 host:port；连上串口后自动发送 start 避免丢行")
    ap.add_argument("--log", help="把原始串口行追加写入该文件")
    ap.add_argument("--exit-on-done", action="store_true", help="收到汇总行后退出（CI 用）")
    args = ap.parse_args()

    auto_reconnect = (not args.exit_on_done) and (not args.no_reconnect)

    base = f"virtedge/{args.device}"
    rx_topic = f"{base}/rx/frame"
    mcu_cmd_topic = f"{base}/mcu_cmd"
    sock_lock = threading.Lock()
    uart_sock: list = [None]
    ctrl_seq = [1]
    stats = {"boot": 0, "inference": 0, "summary": 0, "stream_ready": 0,
             "stream_error": 0, "ctrl_ack": 0, "cal_done": 0,
             "rx_frames": 0, "mcu_cmds": 0, "invalid": 0, "reconnects": 0}

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"bridge-{args.device}-{os.getpid()}")
    client.will_set(f"{base}/status", "offline", qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        c.subscribe(rx_topic, qos=1)
        c.subscribe(mcu_cmd_topic, qos=1)

    def on_message(c, userdata, msg):
        if not msg.payload:
            return
        if msg.topic == rx_topic:
            payload = msg.payload
            is_cmd = False
        elif msg.topic == mcu_cmd_topic:
            try:
                cmd = json.loads(msg.payload.decode("utf-8"))
                if not isinstance(cmd, dict):
                    raise ValueError("mcu_cmd must be JSON object")
                with sock_lock:
                    seq = ctrl_seq[0]
                    ctrl_seq[0] += 1
                payload = protocol.pack_mcu_cmd_json(seq, cmd)
                is_cmd = True
            except Exception as e:
                print(f"[bridge] invalid mcu_cmd: {e}", file=sys.stderr, flush=True)
                return
        else:
            return

        with sock_lock:
            s = uart_sock[0]
            if s is None:
                return
            try:
                s.sendall(payload)
                if is_cmd:
                    stats["mcu_cmds"] += 1
                else:
                    stats["rx_frames"] += 1
            except OSError as e:
                print(f"[bridge] uart tx failed: {e}", file=sys.stderr, flush=True)

    client.on_connect = on_connect
    client.on_message = on_message

    deadline = time.monotonic() + args.connect_timeout
    while True:
        try:
            client.connect(args.mqtt_host, args.mqtt_port, keepalive=30)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    client.loop_start()
    # 清除上一轮残留的 retained 流式与校准状态，避免推流器与看板读取陈旧状态
    for clr in ("stream_ready", "ctrl_ack", "cal_done"):
        client.publish(f"{base}/{clr}", b"", qos=1, retain=True)
    print(f"[bridge] connected to mqtt {args.mqtt_host}:{args.mqtt_port}, topic prefix {base}", flush=True)

    log = open(args.log, "a", encoding="utf-8") if args.log else None
    rc = 0
    try:
        rc = run_uart_bridge_loop(
            client=client,
            device=args.device,
            uart_host=args.uart_host,
            uart_port=args.uart_port,
            connect_timeout=args.connect_timeout,
            auto_reconnect=auto_reconnect,
            reconnect_delay=args.reconnect_delay,
            exit_on_done=args.exit_on_done,
            sock_lock=sock_lock,
            uart_sock=uart_sock,
            stats=stats,
            log=log,
            renode_monitor=args.renode_monitor,
            serial_port=args.serial,
            baud=args.baud,
        )
    except KeyboardInterrupt:
        pass
    finally:
        with sock_lock:
            uart_sock[0] = None
        print(f"[bridge] stats: {json.dumps(stats)}", flush=True)
        client.publish(f"{base}/stream_ready", b"", qos=1, retain=True)
        client.publish(f"{base}/status", "offline", qos=1, retain=True).wait_for_publish(timeout=5)
        client.loop_stop()
        client.disconnect()
        if log:
            log.close()
    return rc


if __name__ == "__main__":
    sys.exit(main())
