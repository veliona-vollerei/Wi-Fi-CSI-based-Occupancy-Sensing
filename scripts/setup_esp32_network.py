"""Interactive & CLI tool to configure ESP32-S3 Wi-Fi/target_ip and Laptop network_config.json.

Usage examples:
  py -3 scripts/setup_esp32_network.py --status
  py -3 scripts/setup_esp32_network.py --provision --port COM5 --ssid "TOTO" --password "..."
  py -3 scripts/setup_esp32_network.py --set-esp-ip 192.168.0.105 --set-laptop-ip auto
  py -3 scripts/setup_esp32_network.py --verify-udp 8
  py -3 scripts/setup_esp32_network.py   (interactive Vietnamese menu)
"""
from __future__ import annotations

import argparse
import base64
import getpass
import json
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import threading
import time

from network_utils import (
    CONFIG_PATH,
    ROOT,
    BackgroundPinger,
    WindowsIcmpPinger,
    detect_laptop_ipv4,
    is_usable_lan_ipv4,
    is_valid_ipv4,
    load_network_config,
    save_network_config,
)
from udp_receiver_test import inspect as inspect_csi_packet

PROVISION_SCRIPT = ROOT / "firmware" / "esp32-csi-node" / "provision.py"


def detect_connected_wifi_ssid() -> str:
    if sys.platform != "win32":
        return ""
    try:
        out = subprocess.check_output(
            ["netsh", "wlan", "show", "interfaces"],
             stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in out.splitlines():
            m = re.match(r"^\s*SSID\s*:\s*(.+?)\s*$", line)
            if m and not line.strip().startswith("BSSID"):
                return m.group(1).strip()
    except Exception:
        pass
    return ""


def list_serial_ports() -> list[tuple[str, str]]:
    try:
        import serial.tools.list_ports

        return [(p.device, p.description) for p in serial.tools.list_ports.comports()]
    except Exception:
        return []


def try_serial_onboarding(
    port: str,
    ssid: str | None,
    password: str | None,
    target_ip: str,
    target_port: int = 5005,
    node_id: int = 1,
    preserve_wifi: bool = False,
) -> bool:
    """Attempt fast non-flash USB serial onboarding (firmware >= 0.8.12)."""
    try:
        import serial
    except ImportError:
        return False

    nonce = secrets.token_hex(8)
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = 115200
        s.timeout = 0.25
        s.dtr = False
        s.rts = False
        s.open()
    except Exception:
        return False

    try:
        s.reset_input_buffer()
        s.write(f"\nRUVIEW_HELLO_V1 {nonce}\n".encode("ascii"))
        s.flush()
        deadline = time.time() + 1.8
        buf = ""
        hello_ok = False
        while time.time() < deadline:
            chunk = s.read(512)
            if chunk:
                buf += chunk.decode("utf-8", errors="replace")
                if f"RUVIEW_HELLO_OK_V1 nonce={nonce}" in buf:
                    hello_ok = True
                    break
        if not hello_ok:
            return False

        if preserve_wifi:
            tok_ssid, tok_pass = "KEEP", "KEEP"
        else:
            tok_ssid = base64.b64encode((ssid or "").encode("utf-8")).decode("ascii")
            tok_pass = base64.b64encode((password or "").encode("utf-8")).decode("ascii")

        cmd = f"RUVIEW_CONFIG_V1 {nonce} {node_id} {target_ip} {target_port} {tok_ssid} {tok_pass}\n"
        s.write(cmd.encode("ascii"))
        s.flush()

        deadline = time.time() + 2.5
        buf = ""
        while time.time() < deadline:
            chunk = s.read(512)
            if chunk:
                buf += chunk.decode("utf-8", errors="replace")
                if f"RUVIEW_CONFIG_OK_V1 nonce={nonce}" in buf:
                    print("[OK] Đã cập nhật cấu hình nhanh qua USB Serial Onboarding!")
                    return True
                if "RUVIEW_CONFIG_ERR_V1" in buf:
                    break
        return False
    finally:
        try:
            s.close()
        except Exception:
            pass


def monitor_serial_for_ip(port: str, seconds: float = 12.0) -> tuple[str | None, list[str]]:
    """Watch ESP32 serial boot output after NVS flash to capture DHCP IP or Wi-Fi auth errors."""
    try:
        import serial
    except ImportError:
        return None, []

    lines_seen: list[str] = []
    got_ip: str | None = None
    try:
        s = serial.Serial()
        s.port = port
        s.baudrate = 115200
        s.timeout = 0.25
        s.dtr = False
        s.rts = False
        s.open()
    except Exception as exc:
        return None, [f"Không mở được {port} để đọc log khởi động: {exc}"]

    ip_pat = re.compile(r"Got IP:\s*(\d+\.\d+\.\d+\.\d+)")
    disc_pat = re.compile(r"WiFi disconnected,\s*reason=(\d+)")
    try:
        deadline = time.time() + seconds
        partial = ""
        while time.time() < deadline:
            chunk = s.read(512)
            if not chunk:
                continue
            partial += chunk.decode("utf-8", errors="replace")
            while "\n" in partial:
                line, partial = partial.split("\n", 1)
                clean = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                if not clean:
                    continue
                lines_seen.append(clean)
                m_ip = ip_pat.search(clean)
                if m_ip and is_usable_lan_ipv4(m_ip.group(1)):
                    got_ip = m_ip.group(1)
                    print(f"  [ESP32] Đã kết nối Wi-Fi! IP của ESP32-S3: {got_ip}")
                    return got_ip, lines_seen
                m_disc = disc_pat.search(clean)
                if m_disc:
                    reason = int(m_disc.group(1))
                    hint = ""
                    if reason in (15, 202, 204):
                        hint = " -> Sai mật khẩu Wi-Fi (kiểm tra chữ O và số 0, chữ hoa/thường)!"
                    elif reason == 201:
                        hint = " -> Không tìm thấy tên Wi-Fi (kiểm tra đúng SSID băng tần 2.4 GHz)!"
                    print(f"  [ESP32] Cảnh báo kết nối Wi-Fi (reason={reason}){hint}")
        return got_ip, lines_seen
    finally:
        try:
            s.close()
        except Exception:
            pass


def provision_esp32(
    port: str,
    ssid: str,
    password: str,
    target_ip: str,
    target_port: int = 5005,
    node_id: int = 1,
    chip: str = "auto",
) -> dict:
    """Write Wi-Fi SSID, Password, Laptop target_ip, and UDP port into ESP32-S3 NVS."""
    if not is_usable_lan_ipv4(target_ip):
        raise ValueError(f"IP Laptop không hợp lệ cho mạng LAN: {target_ip}")
    if not ssid:
        raise ValueError("Tên Wi-Fi (SSID) không được để trống.")

    print(f"\n--- Đang nạp cấu hình mạng xuống mạch ESP32-S3 ({port}) ---")
    print(f"  Wi-Fi SSID : {ssid}")
    print(f"  IP Laptop  : {target_ip} (UDP Port {target_port})")
    print(f"  Node ID    : {node_id}")

    used_method = "nvs_flash"
    if len(password) >= 8 and try_serial_onboarding(
        port=port,
        ssid=ssid,
        password=password,
        target_ip=target_ip,
        target_port=target_port,
        node_id=node_id,
    ):
        used_method = "serial_onboarding"
    else:
        cmd = [
            sys.executable,
            str(PROVISION_SCRIPT),
            "--reset",
            "--port",
            port,
            "--chip",
            chip,
            "--ssid",
            ssid,
            "--password",
            password,
            "--target-ip",
            target_ip,
            "--target-port",
            str(target_port),
            "--node-id",
            str(node_id),
        ]
        subprocess.check_call(cmd)

    print("Đang đợi ESP32-S3 khởi động lại và nhận IP từ Router (~10 giây)...")
    esp_ip, boot_lines = monitor_serial_for_ip(port, seconds=12.0)

    updates = {
        "com_port": port,
        "wifi_ssid": ssid,
        "udp_port": target_port,
        "node_id": node_id,
    }
    if esp_ip:
        updates["esp32_ip"] = esp_ip
    else:
        updates["esp32_ip"] = "auto"
    cfg = save_network_config(updates)
    return {
        "method": used_method,
        "esp32_ip_from_serial": esp_ip,
        "config": cfg,
        "boot_tail": boot_lines[-8:],
    }


def verify_udp_stream(seconds: float = 8.0) -> dict:
    """Listen on UDP port 5005 and verify live 384-byte CSI packets from ESP32-S3."""
    cfg = load_network_config()
    port = cfg["udp_port"]
    esp_ip = cfg["resolved_esp32_ip"]
    laptop_ip = cfg["resolved_laptop_ip"]

    print(f"\n--- Kiểm tra thu sóng CSI trực tiếp ({seconds:.0f} giây) ---")
    print(f"  IP Laptop nhận gói : {laptop_ip}:{port} (lắng nghe 0.0.0.0:{port})")
    print(f"  IP ESP32-S3 mục tiêu: {esp_ip or 'auto (tự bắt từ gói UDP đầu tiên)'}")

    stop_ev = threading.Event()
    pinger = BackgroundPinger(target_ip=esp_ip, rate_hz=cfg["ping_hz"], stop_event=stop_ev)
    pinger.start()

    csi_384 = 0
    total_udp = 0
    discovered_ip: str | None = esp_ip
    sample_rssi: list[int] = []
    nodes_seen: set[int] = set()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as exc:
        pinger.stop()
        print(f"  [LỖI] Cổng UDP {port} đang được dùng bởi chương trình khác (có thể Web 3D đang chạy): {exc}")
        return {"ok": False, "reason": "port_in_use", "detail": str(exc)}

    sock.settimeout(0.25)
    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < seconds:
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            total_udp += 1
            try:
                item = inspect_csi_packet(data)
            except ValueError:
                continue
            if item.get("kind") != "csi":
                continue
            if discovered_ip != addr[0]:
                discovered_ip = addr[0]
                pinger.set_target(discovered_ip)
                save_network_config({"esp32_ip": discovered_ip})
                print(f"  [TỰ ĐỘNG BẮT IP] Phát hiện ESP32-S3 tại địa chỉ: {discovered_ip}")
            nodes_seen.add(int(item["node"]))
            if item["length"] in (384, 612):
                csi_384 += 1
                sample_rssi.append(int(item["rssi"]))
    finally:
        sock.close()
        pinger.stop()

    elapsed = max(0.1, time.perf_counter() - t0)
    rate = csi_384 / elapsed
    mean_rssi = round(sum(sample_rssi) / len(sample_rssi), 1) if sample_rssi else None
    ok = csi_384 > 0
    if ok:
        print(
            f"  [THÀNH CÔNG] Nhận {csi_384} gói CSI hợp lệ 384B/612B ({rate:.1f} pkt/s) từ ESP32-S3 "
            f"IP={discovered_ip}, Node={sorted(nodes_seen)}, RSSI trung bình={mean_rssi} dBm!"
        )
    else:
        print("  [CHƯA NHẬN ĐƯỢC GÓI CSI 384B] Kiểm tra 3 điểm sau:")
        print(f"    1. Mạch ESP32-S3 đã được nạp đúng Wi-Fi 2.4 GHz và IP Laptop ({laptop_ip}) chưa?")
        print("    2. Windows Firewall đã mở cổng UDP 5005 chưa? (Chạy Administrator: powershell -ExecutionPolicy Bypass -File scripts\\allow_lan_demo.ps1)")
        print("    3. Router Wi-Fi có bật 'AP Isolation / Client Isolation' (chặn các thiết bị LAN nhìn thấy nhau) không?")

    return {
        "ok": ok,
        "duration_s": round(elapsed, 2),
        "laptop_ip": laptop_ip,
        "udp_port": port,
        "esp32_ip": discovered_ip,
        "csi_384_packets": csi_384,
        "total_udp_packets": total_udp,
        "csi_384_rate_hz": round(rate, 2),
        "mean_rssi_dbm": mean_rssi,
    }


def print_status() -> dict:
    cfg = load_network_config()
    ssid = detect_connected_wifi_ssid()
    ports = list_serial_ports()
    print("==================================================================")
    print("  TRẠNG THÁI CẤU HÌNH MẠNG WI-FI CSI (ESP32-S3 <-> LAPTOP)")
    print("==================================================================")
    print(f"  File cấu hình       : {CONFIG_PATH}")
    print(f"  Wi-Fi Laptop đang nối: {ssid or '(không rõ)'}")
    print(f"  IP Laptop hiện tại  : {cfg['resolved_laptop_ip']} (cấu hình: {cfg['laptop_ip']})")
    print(f"  Cổng UDP nhận CSI   : {cfg['udp_port']}")
    print(f"  IP mạch ESP32-S3    : {cfg['resolved_esp32_ip'] or 'auto (tự bắt từ gói UDP)'} (cấu hình: {cfg['esp32_ip']})")
    print(f"  Node ID / Xung Ping : Node {cfg['node_id']} / {cfg['ping_hz']} Hz")
    print(f"  Cổng USB COM cắm sẵn: {', '.join(f'{d} ({desc})' for d, desc in ports) if ports else '(chưa cắm cáp USB)'}")
    if cfg["resolved_esp32_ip"]:
        with WindowsIcmpPinger(timeout_ms=400) as p:
            res = p.ping_once(cfg["resolved_esp32_ip"])
        ping_txt = f"ONLINE ({res['rtt_ms']:.0f} ms)" if res["reply_ok"] else "KHÔNG PHẢN HỒI PING"
        print(f"  Kiểm tra Ping ESP32 : {ping_txt}")
    print("==================================================================")
    return cfg


def interactive_menu() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = print_status()
    ssid_now = detect_connected_wifi_ssid() or cfg.get("wifi_ssid") or ""
    ports = list_serial_ports()
    default_port = ports[0][0] if ports else cfg.get("com_port", "COM5")

    print("\nChọn thao tác:")
    print("  [1] Cắm cáp USB nạp Wi-Fi + IP Laptop mới xuống mạch ESP32-S3 (Khuyên dùng)")
    print("  [2] Chỉ điền / sửa tay IP của ESP32-S3 và Laptop trong network_config.json")
    print("  [3] Kiểm tra thu sóng UDP CSI trực tiếp trong 8 giây")
    print("  [0] Thoát")
    choice = input("\nNhập lựa chọn (1/2/3/0) [mặc định 1]: ").strip() or "1"

    if choice == "1":
        port = input(f"  Cổng COM của ESP32-S3 [{default_port}]: ").strip() or default_port
        ssid = input(f"  Tên Wi-Fi 2.4 GHz (SSID) [{ssid_now}]: ").strip() or ssid_now
        pwd = getpass.getpass("  Mật khẩu Wi-Fi (nhập xong nhấn Enter): ")
        lap_default = cfg["resolved_laptop_ip"]
        lap_ip = input(f"  IP của Laptop nhận gói CSI [{lap_default}]: ").strip() or lap_default
        udp_p = int(input(f"  Cổng UDP [{cfg['udp_port']}]: ").strip() or cfg["udp_port"])
        provision_esp32(port=port, ssid=ssid, password=pwd, target_ip=lap_ip, target_port=udp_p, node_id=cfg["node_id"])
        verify_udp_stream(seconds=8.0)
    elif choice == "2":
        lap_in = input(f"  IP Laptop ('auto' hoặc IPv4, hiện tại={cfg['laptop_ip']}, thực tế={cfg['resolved_laptop_ip']}) [{cfg['laptop_ip']}]: ").strip() or cfg["laptop_ip"]
        esp_in = input(f"  IP ESP32-S3 ('auto' hoặc IPv4, hiện tại={cfg['esp32_ip']}) [{cfg['esp32_ip']}]: ").strip() or cfg["esp32_ip"]
        udp_in = int(input(f"  Cổng UDP [{cfg['udp_port']}]: ").strip() or cfg["udp_port"])
        if lap_in != "auto" and not is_usable_lan_ipv4(lap_in):
            print(f"  [LỖI] IP Laptop '{lap_in}' không hợp lệ!")
            return
        if esp_in != "auto" and not is_valid_ipv4(esp_in):
            print(f"  [LỖI] IP ESP32-S3 '{esp_in}' không hợp lệ!")
            return
        save_network_config({"laptop_ip": lap_in, "esp32_ip": esp_in, "udp_port": udp_in})
        print("  [OK] Đã lưu cấu hình vào network_config.json!")
        print_status()
    elif choice == "3":
        verify_udp_stream(seconds=8.0)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Cấu hình IP mạng cho ESP32-S3 & Laptop")
    p.add_argument("--status", action="store_true", help="Hiển thị trạng thái IP hiện tại")
    p.add_argument("--provision", action="store_true", help="Nạp Wi-Fi + IP Laptop xuống ESP32-S3 qua cổng USB COM")
    p.add_argument("--port", help="Cổng COM của ESP32-S3 (VD: COM5)")
    p.add_argument("--chip", default="auto", help="Loại chip esptool (mặc định: auto)")
    p.add_argument("--ssid", help="Tên Wi-Fi 2.4 GHz")
    p.add_argument("--password", help="Mật khẩu Wi-Fi")
    p.add_argument("--target-ip", help="IP của Laptop nhận UDP CSI (mặc định: tự dò IP Wi-Fi Laptop)")
    p.add_argument("--udp-port", type=int, help="Cổng UDP nhận CSI (mặc định: 5005)")
    p.add_argument("--node-id", type=int, help="Node ID (mặc định: 1)")
    p.add_argument("--set-esp-ip", help="Ghi esp32_ip ('auto' hoặc IPv4) vào network_config.json")
    p.add_argument("--set-laptop-ip", help="Ghi laptop_ip ('auto' hoặc IPv4) vào network_config.json")
    p.add_argument("--verify-udp", type=float, metavar="SECONDS", help="Nghe thử gói CSI trên cổng UDP trong N giây")
    args = p.parse_args(argv)

    if not any([args.status, args.provision, args.set_esp_ip, args.set_laptop_ip, args.verify_udp]):
        interactive_menu()
        return 0

    cfg = load_network_config()
    updates = {}
    if args.set_laptop_ip:
        if args.set_laptop_ip != "auto" and not is_usable_lan_ipv4(args.set_laptop_ip):
            p.error(f"IP Laptop không hợp lệ: {args.set_laptop_ip}")
        updates["laptop_ip"] = args.set_laptop_ip
    if args.set_esp_ip:
        if args.set_esp_ip != "auto" and not is_valid_ipv4(args.set_esp_ip):
            p.error(f"IP ESP32-S3 không hợp lệ: {args.set_esp_ip}")
        updates["esp32_ip"] = args.set_esp_ip
    if args.udp_port:
        updates["udp_port"] = args.udp_port
    if args.node_id:
        updates["node_id"] = args.node_id
    if updates:
        cfg = save_network_config(updates)

    if args.provision:
        port = args.port or cfg.get("com_port") or "COM5"
        ssid = args.ssid or detect_connected_wifi_ssid() or cfg.get("wifi_ssid")
        if not ssid:
            p.error("Cần truyền --ssid <Tên_WiFi>")
        password = args.password if args.password is not None else getpass.getpass(f"Nhập mật khẩu Wi-Fi '{ssid}': ")
        target_ip = args.target_ip or detect_laptop_ipv4()
        udp_port = args.udp_port or cfg["udp_port"]
        node_id = args.node_id or cfg["node_id"]
        provision_esp32(
            port=port,
            ssid=ssid,
            password=password,
            target_ip=target_ip,
            target_port=udp_port,
            node_id=node_id,
            chip=args.chip,
        )

    if args.status:
        print_status()

    if args.verify_udp:
        res = verify_udp_stream(seconds=args.verify_udp)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["ok"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
