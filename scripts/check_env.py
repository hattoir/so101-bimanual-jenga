"""SO-101 模倣学習・シミュレーション環境のヘルスチェック・ハードウェア検出スクリプト。"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_pytorch() -> None:
    print("=== PyTorch / CUDA ===")
    try:
        import torch

        print(f"torch: {torch.__version__}")
        cuda_ok = torch.cuda.is_available()
        print(f"CUDA available: {cuda_ok}")
        if cuda_ok:
            print(f"Device: {torch.cuda.get_device_name(0)}")
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"VRAM: {vram_gb:.2f} GB")
        else:
            print(
                "  [INFO] CUDA が無効です。Ubuntu 側で NVIDIA ドライバ (nvidia-driver-595-open 等) が未導入または再起動待ちの可能性があります。"
            )
    except Exception as exc:
        print(f"[NG] torch import failed: {exc}")


def check_packages() -> None:
    print("\n=== Packages ===")
    for pkg in ("lerobot", "mujoco", "rustypot", "datasets", "av", "rerun", "cv2", "serial"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"[OK] {pkg}: {ver}")
        except Exception as exc:
            print(f"[NG] {pkg}: {exc}")


def check_serial_ports() -> None:
    print("\n=== Serial Ports (SO-101) ===")
    try:
        from serial.tools import list_ports

        ports = [p for p in list_ports.comports() if p.vid is not None or "ACM" in p.device or "USB" in p.device]
        if not ports:
            print("No USB serial ports found.")
            return
        for p in ports:
            readable = os.access(p.device, os.R_OK | os.W_OK)
            perm = "RW OK" if readable else "PERMISSION DENIED (要 dialout グループ / chmod)"
            print(
                f"  {p.device}: {p.description} | "
                f"VID={p.vid} PID={p.pid} SN={p.serial_number} [{perm}]"
            )
    except Exception as exc:
        print(f"[NG] serial port scan failed: {exc}")


def check_cameras(max_index: int = 5) -> None:
    print("\n=== Cameras (OpenCV) ===")
    try:
        import cv2

        found = False
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                ok, _ = cap.read()
                status = "frame OK" if ok else "frame NG"
                print(f"  index {idx}: {w}x{h} @ {fps:.1f}fps ({status})")
                found = True
                cap.release()
        if not found:
            print("No cameras opened.")
    except Exception as exc:
        print(f"[NG] camera scan failed: {exc}")


def check_mujoco_sim() -> None:
    print("\n=== MuJoCo Simulation (SO-101 Tabletop) ===")
    try:
        if sys.platform.startswith("linux") and "MUJOCO_GL" not in os.environ:
            os.environ["MUJOCO_GL"] = "egl"
        sys.path.insert(0, str(ROOT))
        from sim.so101_mujoco.env import SO101TabletopMuJoCoEnv

        env = SO101TabletopMuJoCoEnv(cameras=("wrist", "front"))
        obs, info = env.reset(seed=0)
        wrist_shape = obs["pixels"]["wrist"].shape
        state_shape = obs["agent_pos"].shape
        env.close()
        print(
            f"[OK] SO101TabletopMuJoCoEnv: state={state_shape}, wrist={wrist_shape}, "
            f"dist_grip_cube={info['metrics']['dist_grip_cube']:.3f}m"
        )
    except Exception as exc:
        print(f"[NG] MuJoCo simulation check failed: {exc}")


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    check_pytorch()
    check_packages()
    check_serial_ports()
    check_cameras()
    check_mujoco_sim()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
