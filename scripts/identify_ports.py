"""COMポートに接続された SO-101 の Leader / Follower を動きで自動判別し、config/hardware.json に保存する。"""

from __future__ import annotations

import json
from pathlib import Path
from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "hardware.json"


def find_so101_ports() -> list[dict[str, str]]:
    ports = []
    for p in list_ports.comports():
        # CH343 (VID=0x1A86=6790, PID=0x55D3=21971) または説明に CH343 / Serial を含むもの
        if p.vid == 0x1A86 or "CH343" in (p.description or ""):
            ports.append(
                {
                    "device": p.device,
                    "serial_number": p.serial_number or "",
                    "description": p.description or "",
                }
            )
    return sorted(ports, key=lambda x: x["device"])


def read_positions(port: str) -> list[int]:
    motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i in range(1, 7)}
    bus = SerialMotorsBus(port=port, motors=motors)
    bus.connect(handshake=False)
    try:
        return [int(bus.read("Present_Position", f"m{i}", normalize=False)) for i in range(1, 7)]
    finally:
        bus.disconnect()


def main() -> int:
    ports = find_so101_ports()
    if len(ports) < 2:
        print(f"SO-101 用のシリアルポートが 2 つ見つかりませんでした（検出: {ports}）。")
        return 1

    print("検出されたポート:")
    for p in ports:
        print(f"  - {p['device']} (SN={p['serial_number']}, {p['description']})")

    before = {p["device"]: read_positions(p["device"]) for p in ports}
    print("\n現在の位置を読み取りました。")
    print("👉 【操作】**Leader アーム（操作側）だけ**を少し動かしてから Enter キーを押してください...")
    input()

    after = {p["device"]: read_positions(p["device"]) for p in ports}

    deltas = {}
    for dev in before:
        diff = sum(abs(a - b) for a, b in zip(before[dev], after[dev]))
        deltas[dev] = diff
        print(f"  {dev} の変化量合計: {diff}")

    leader_dev = max(deltas, key=deltas.get)
    follower_devs = [d for d in deltas if d != leader_dev]
    if deltas[leader_dev] < 15:
        print("\n[エラー] 動きが小さすぎて判別できませんでした。もう少し大きく動かして再実行してください。")
        return 1

    follower_dev = follower_devs[0]
    port_map = {p["device"]: p for p in ports}

    config = {
        "leader": {
            "port": leader_dev,
            "serial_number": port_map[leader_dev]["serial_number"],
            "id": "so101_leader",
        },
        "follower": {
            "port": follower_dev,
            "serial_number": port_map[follower_dev]["serial_number"],
            "id": "so101_follower",
        },
        "cameras": {
            "wrist": {
                "type": "opencv",
                "index_or_path": 1,
                "width": 640,
                "height": 480,
                "fps": 30,
            }
        },
    }

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[完了] 判別結果を保存しました: {CONFIG_PATH}")
    print(f"  Leader  : {leader_dev} (SN={config['leader']['serial_number']})")
    print(f"  Follower: {follower_dev} (SN={config['follower']['serial_number']})")
    print(f"  Camera  : wrist = OpenCV index 1 (640x480 @ 30fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
