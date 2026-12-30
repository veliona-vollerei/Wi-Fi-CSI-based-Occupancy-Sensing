"""Shared network configuration, IPv4 auto-detection, and native Windows 10 Hz ICMP pinger.

Replaces hardcoded 192.168.1.x addresses and external C:/Users/dinht/ruview-traffic dependencies.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
import ipaddress
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "network_config.json"

DEFAULT_CONFIG = {
    "laptop_ip": "auto",
    "udp_port": 5005,
    "esp32_ip": "auto",
    "com_port": "COM5",
    "wifi_ssid": "",
    "node_id": 1,
    "ping_hz": 12,
}


def is_valid_ipv4(value: str | None) -> bool:
    if not value or not isinstance(value, str):
        return False
    try:
        addr = ipaddress.IPv4Address(value.strip())
        return not (addr.is_unspecified or addr.is_multicast)
    except ipaddress.AddressValueError:
        return False


def is_usable_lan_ipv4(value: str | None) -> bool:
    if not is_valid_ipv4(value):
        return False
    addr = ipaddress.IPv4Address(value.strip())
    return not (addr.is_loopback or addr.is_link_local)


def detect_laptop_ipv4(preferred_peer: str | None = None) -> str:
    """Detect the active Wi-Fi/LAN IPv4 address of this laptop (e.g. 192.168.0.6)."""
    targets = []
    if is_usable_lan_ipv4(preferred_peer):
        targets.append(preferred_peer.strip())
    targets.extend(["8.8.8.8", "1.1.1.1", "192.168.0.1", "192.168.1.1"])
    for target in targets:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 80))
                ip = s.getsockname()[0]
                if is_usable_lan_ipv4(ip):
                    return ip
        except OSError:
            continue

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if is_usable_lan_ipv4(ip):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def load_network_config(path: Path | None = None) -> dict:
    cfg_path = Path(path) if path else CONFIG_PATH
    cfg = dict(DEFAULT_CONFIG)
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                for k in DEFAULT_CONFIG:
                    if k in raw and raw[k] is not None:
                        cfg[k] = raw[k]
        except (OSError, json.JSONDecodeError):
            pass

    # Environment variable overrides
    if os.environ.get("CSI_LAPTOP_IP"):
        cfg["laptop_ip"] = os.environ["CSI_LAPTOP_IP"].strip()
    if os.environ.get("CSI_ESP_IP"):
        cfg["esp32_ip"] = os.environ["CSI_ESP_IP"].strip()
    if os.environ.get("CSI_UDP_PORT"):
        cfg["udp_port"] = int(os.environ["CSI_UDP_PORT"])
    if os.environ.get("CSI_PING_HZ"):
        cfg["ping_hz"] = int(os.environ["CSI_PING_HZ"])
    if os.environ.get("CSI_COM_PORT"):
        cfg["com_port"] = os.environ["CSI_COM_PORT"].strip()

    cfg["udp_port"] = int(cfg["udp_port"])
    cfg["node_id"] = int(cfg["node_id"])
    cfg["ping_hz"] = max(0, int(cfg["ping_hz"]))

    esp_raw = str(cfg.get("esp32_ip", "auto")).strip()
    resolved_esp = esp_raw if is_valid_ipv4(esp_raw) else None

    lap_raw = str(cfg.get("laptop_ip", "auto")).strip()
    resolved_lap = lap_raw if is_usable_lan_ipv4(lap_raw) else detect_laptop_ipv4(resolved_esp)

    cfg["resolved_laptop_ip"] = resolved_lap
    cfg["resolved_esp32_ip"] = resolved_esp
    return cfg


def save_network_config(updates: dict, path: Path | None = None) -> dict:
    cfg_path = Path(path) if path else CONFIG_PATH
    current = dict(DEFAULT_CONFIG)
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                for k in DEFAULT_CONFIG:
                    if k in loaded and loaded[k] is not None:
                        current[k] = loaded[k]
        except (OSError, json.JSONDecodeError):
            pass

    for k in DEFAULT_CONFIG:
        if k in updates and updates[k] is not None:
            current[k] = updates[k]
    # Never persist Wi-Fi password on disk
    current.pop("password", None)
    current.pop("wifi_password", None)

    cfg_path.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return load_network_config(cfg_path)


class _IpOptionInformation(ctypes.Structure):
    _fields_ = [
        ("Ttl", ctypes.c_ubyte),
        ("Tos", ctypes.c_ubyte),
        ("Flags", ctypes.c_ubyte),
        ("OptionsSize", ctypes.c_ubyte),
        ("OptionsData", ctypes.c_void_p),
    ]


class _IcmpEchoReply(ctypes.Structure):
    _fields_ = [
        ("Address", wintypes.DWORD),
        ("Status", wintypes.ULONG),
        ("RoundTripTime", wintypes.ULONG),
        ("DataSize", wintypes.WORD),
        ("Reserved", wintypes.WORD),
        ("Data", ctypes.c_void_p),
        ("Options", _IpOptionInformation),
    ]


class WindowsIcmpPinger:
    """Zero-admin native Windows ICMP Echo generator via iphlpapi.dll (IcmpSendEcho)."""

    def __init__(self, timeout_ms: int = 250, payload_size: int = 32):
        self.timeout_ms = max(20, int(timeout_ms))
        self._payload = (b"WiFiCSIv3Ping" * ((payload_size // 13) + 1))[:payload_size]
        self._handle = None
        self._iphlpapi = None
        if sys.platform == "win32":
            self._iphlpapi = ctypes.windll.iphlpapi
            self._iphlpapi.IcmpCreateFile.argtypes = []
            self._iphlpapi.IcmpCreateFile.restype = wintypes.HANDLE
            self._iphlpapi.IcmpCloseHandle.argtypes = [wintypes.HANDLE]
            self._iphlpapi.IcmpCloseHandle.restype = wintypes.BOOL
            self._iphlpapi.IcmpSendEcho.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                ctypes.c_void_p,
                wintypes.WORD,
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                wintypes.DWORD,
            ]
            self._iphlpapi.IcmpSendEcho.restype = wintypes.DWORD
            self._handle = self._iphlpapi.IcmpCreateFile()

    def ping_once(self, target_ip: str) -> dict:
        call_ns = time.perf_counter_ns()
        if not is_valid_ipv4(target_ip):
            return {"target": target_ip, "api_call_monotonic_ns": call_ns, "reply_ok": False, "timed_out": True, "rtt_ms": None}

        if self._iphlpapi is None or not self._handle or self._handle == wintypes.HANDLE(-1).value:
            return {"target": target_ip, "api_call_monotonic_ns": call_ns, "reply_ok": False, "timed_out": True, "rtt_ms": None}

        dest_dword = struct.unpack("<I", socket.inet_aton(target_ip.strip()))[0]
        reply_buf_size = ctypes.sizeof(_IcmpEchoReply) + len(self._payload) + 64
        reply_buf = ctypes.create_string_buffer(reply_buf_size)
        count = self._iphlpapi.IcmpSendEcho(
            self._handle,
            dest_dword,
            self._payload,
            len(self._payload),
            None,
            reply_buf,
            reply_buf_size,
            self.timeout_ms,
        )
        if count > 0:
            reply = _IcmpEchoReply.from_buffer(reply_buf)
            ok = reply.Status == 0
            return {
                "target": target_ip,
                "api_call_monotonic_ns": call_ns,
                "reply_ok": ok,
                "timed_out": not ok,
                "rtt_ms": float(reply.RoundTripTime) if ok else None,
            }
        return {"target": target_ip, "api_call_monotonic_ns": call_ns, "reply_ok": False, "timed_out": True, "rtt_ms": None}

    def close(self) -> None:
        if self._iphlpapi is not None and self._handle:
            try:
                self._iphlpapi.IcmpCloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None

    def __enter__(self) -> "WindowsIcmpPinger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def warm_subnet_arp(local_ip: str | None = None, timeout_ms: int = 80) -> None:
    """Quickly probe /24 neighbors so ESP32 lwIP resolves Laptop ARP and exits sendto ENOMEM even if DHCP IP changed."""
    ip = local_ip if is_usable_lan_ipv4(local_ip) else detect_laptop_ipv4()
    if not is_usable_lan_ipv4(ip):
        return
    prefix = ".".join(ip.split(".")[:3])
    self_host = int(ip.split(".")[3])

    def _probe(host_id: int) -> None:
        with WindowsIcmpPinger(timeout_ms=timeout_ms) as p:
            p.ping_once(f"{prefix}.{host_id}")

    with ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(_probe, [h for h in range(1, 255) if h != self_host]))


class BackgroundPinger:
    """Maintains steady 10 Hz ICMP Echo traffic to ESP32-S3 (supports auto-learned IP + /24 ARP wake-up)."""

    def __init__(self, target_ip: str | None = None, rate_hz: int = 10, stop_event: threading.Event | None = None):
        self._lock = threading.Lock()
        self._target_ip = target_ip.strip() if is_valid_ipv4(target_ip) else None
        self.rate_hz = max(0, int(rate_hz))
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self._thread: threading.Thread | None = None
        self.sent_count = 0
        self.reply_count = 0
        self._last_reply_mono = time.monotonic()

    @property
    def target_ip(self) -> str | None:
        with self._lock:
            return self._target_ip

    def set_target(self, ip: str | None) -> bool:
        if not is_valid_ipv4(ip):
            return False
        clean_ip = ip.strip()
        with self._lock:
            changed = self._target_ip != clean_ip
            self._target_ip = clean_ip
        return changed

    def start(self) -> None:
        if self.rate_hz <= 0 or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._run, name="csi-icmp-10hz", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        period_s = 1.0 / max(1, self.rate_hz)
        timeout_ms = min(250, max(50, int(period_s * 800)))
        with WindowsIcmpPinger(timeout_ms=timeout_ms) as pinger:
            next_tick = time.perf_counter()
            last_sweep = 0.0
            while not self.stop_event.is_set():
                target = self.target_ip
                now_m = time.monotonic()
                if not target:
                    if now_m - last_sweep >= 5.0:
                        last_sweep = now_m
                        warm_subnet_arp(timeout_ms=60)
                    self.stop_event.wait(0.2)
                    next_tick = time.perf_counter()
                    continue
                res = pinger.ping_once(target)
                self.sent_count += 1
                if res["reply_ok"]:
                    self.reply_count += 1
                    self._last_reply_mono = now_m
                elif now_m - self._last_reply_mono >= 8.0 and now_m - last_sweep >= 10.0:
                    # Configured ESP32 IP stopped replying (DHCP lease changed?) -> wake /24 ARP so new IP streams to 5005
                    last_sweep = now_m
                    warm_subnet_arp(timeout_ms=60)
                next_tick += period_s
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    self.stop_event.wait(sleep_s)
                else:
                    next_tick = time.perf_counter()

    def stop(self, timeout: float = 2.0) -> None:
        self.stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
