"""SO-101 キャリブレーション・テレオペ・データ収集・学習・推論・MuJoCoシミュレーション統合ランチャー。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parent.parent
IS_WINDOWS = sys.platform == "win32"
VENV_BIN = ROOT / ".venv" / ("Scripts" if IS_WINDOWS else "bin")
CONFIG_PATH = ROOT / "config" / "hardware.json"
SIM_HUB_PATH = ROOT / "sim" / "so101_mujoco"
SIM_SCENE_XML = ROOT / "sim" / "SO-ARM100" / "Simulation" / "SO101" / "scene_tabletop.xml"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"{CONFIG_PATH} が見つかりません。先に `python scripts/identify_ports.py` を実行してください。"
        )
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_port(entry: dict) -> str:
    """USB シリアル番号から現在のシリアルポートを解決する（見つからなければ保存済み port を返す）。"""
    target_sn = entry.get("serial_number")
    if target_sn:
        for p in list_ports.comports():
            if p.serial_number == target_sn:
                return p.device
    return entry["port"]


def resolve_camera_index(cfg: dict) -> int | str:
    """Linux では /sys/class/video4linux/video*/name から device_name に一致する最小 index を自動解決する。"""
    target_name = cfg.get("device_name")
    if not IS_WINDOWS and target_name:
        v4l_root = Path("/sys/class/video4linux")
        if v4l_root.exists():
            candidates = []
            for dev_dir in v4l_root.glob("video*"):
                name_file = dev_dir / "name"
                suffix = dev_dir.name.removeprefix("video")
                if suffix.isdigit() and name_file.exists():
                    dev_title = name_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if target_name.lower() in dev_title.lower():
                        candidates.append(int(suffix))
            if candidates:
                return min(candidates)
    return cfg["index_or_path"]


def format_cameras_arg(cameras: dict) -> str:
    """lerobot CLI が受け付ける draccus dict 文字列に整形する。"""
    allowed_keys = {"type", "index_or_path", "width", "height", "fps"}
    items = []
    for name, cfg in cameras.items():
        resolved = dict(cfg)
        resolved["index_or_path"] = resolve_camera_index(cfg)
        fields = ", ".join(f"{k}: {v}" for k, v in resolved.items() if k in allowed_keys)
        items.append(f"{name}: {{{fields}}}")
    return "{ " + ", ".join(items) + " }"


def build_robot_args(cfg: dict, use_sim: bool, include_cameras: bool = False) -> list[str]:
    """実機 Follower または MuJoCo SimRobot 用の CLI 引数を構築する。"""
    if use_sim:
        return [
            "--robot.type=sim",
            "--robot.env.type=envhub",
            f"--robot.env.hub_path={SIM_HUB_PATH}",
            "--robot.env.trust_remote_code=true",
        ]
    follower_port = resolve_port(cfg["follower"])
    args = [
        "--robot.type=so101_follower",
        f"--robot.port={follower_port}",
        f"--robot.id={cfg['follower']['id']}",
    ]
    if include_cameras and cfg.get("cameras"):
        args.append(f"--robot.cameras={format_cameras_arg(cfg['cameras'])}")
    return args


def run_lerobot(
    exe_name: str,
    args: list[str],
    dry_run: bool = False,
    extra_env: dict[str, str] | None = None,
) -> int:
    suffix = ".exe" if IS_WINDOWS else ""
    exe_path = VENV_BIN / f"{exe_name}{suffix}"
    cmd = [str(exe_path), *args]
    print("実行コマンド:")
    print(" ", " ".join(cmd))
    if dry_run:
        return 0
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PATH"] = str(VENV_BIN) + os.pathsep + env.get("PATH", "")
    if not IS_WINDOWS and "MUJOCO_GL" not in env:
        env["MUJOCO_GL"] = "egl"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(cmd, env=env, cwd=str(ROOT)).returncode


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg = load_config()
    if args.role == "leader":
        port = resolve_port(cfg["leader"])
        cli_args = [
            "--teleop.type=so101_leader",
            f"--teleop.port={port}",
            f"--teleop.id={cfg['leader']['id']}",
        ]
    else:
        port = resolve_port(cfg["follower"])
        cli_args = [
            "--robot.type=so101_follower",
            f"--robot.port={port}",
            f"--robot.id={cfg['follower']['id']}",
        ]
    return run_lerobot("lerobot-calibrate", cli_args, dry_run=args.dry_run)


def cmd_teleop(args: argparse.Namespace) -> int:
    cfg = load_config()
    leader_port = resolve_port(cfg["leader"])
    cli_args = [
        *build_robot_args(cfg, use_sim=args.sim, include_cameras=args.display),
        "--teleop.type=so101_leader",
        f"--teleop.port={leader_port}",
        f"--teleop.id={cfg['leader']['id']}",
        f"--fps={args.fps}",
    ]
    if args.display:
        cli_args.append("--display_data=true")
    extra_env = {"SO101_SIM_VIEWER": "1"} if getattr(args, "viewer", False) else None
    return run_lerobot("lerobot-teleoperate", cli_args, dry_run=args.dry_run, extra_env=extra_env)


def cmd_record(args: argparse.Namespace) -> int:
    cfg = load_config()
    leader_port = resolve_port(cfg["leader"])
    dataset_root = ROOT / "data" / args.repo_id.replace("/", "_")
    cli_args = [
        *build_robot_args(cfg, use_sim=args.sim, include_cameras=not args.no_camera),
        "--teleop.type=so101_leader",
        f"--teleop.port={leader_port}",
        f"--teleop.id={cfg['leader']['id']}",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={dataset_root}",
        f"--dataset.single_task={args.task}",
        f"--dataset.num_episodes={args.episodes}",
        f"--dataset.episode_time_s={args.episode_time}",
        f"--dataset.reset_time_s={args.reset_time}",
        f"--dataset.fps={args.fps}",
        "--dataset.push_to_hub=false",
        f"--display_data={'true' if args.display else 'false'}",
    ]
    extra_env = {"SO101_SIM_VIEWER": "1"} if getattr(args, "viewer", False) else None
    return run_lerobot("lerobot-record", cli_args, dry_run=args.dry_run, extra_env=extra_env)


def cmd_train(args: argparse.Namespace) -> int:
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset_root = ROOT / "data" / args.repo_id.replace("/", "_")
    job_name = args.job_name or f"{args.policy}_{args.repo_id.replace('/', '_')}"
    output_dir = ROOT / "outputs" / "train" / job_name
    cli_args = [
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={dataset_root}",
        f"--policy.type={args.policy}",
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        f"--output_dir={output_dir}",
        f"--job_name={job_name}",
        f"--batch_size={args.batch_size}",
        f"--steps={args.steps}",
    ]
    return run_lerobot("lerobot-train", cli_args, dry_run=args.dry_run)


def cmd_eval(args: argparse.Namespace) -> int:
    import torch

    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.sim and not args.with_leader:
        cli_args = [
            f"--policy.path={args.policy_path}",
            f"--policy.device={device}",
            "--env.type=envhub",
            f"--env.hub_path={SIM_HUB_PATH}",
            "--env.trust_remote_code=true",
            f"--eval.n_episodes={args.episodes}",
            "--eval.batch_size=1",
        ]
        extra_env = {"SO101_SIM_VIEWER": "1"} if getattr(args, "viewer", False) else None
        return run_lerobot("lerobot-eval", cli_args, dry_run=args.dry_run, extra_env=extra_env)

    leader_port = resolve_port(cfg["leader"])
    dataset_root = ROOT / "data" / args.repo_id.replace("/", "_")
    cli_args = [
        *build_robot_args(cfg, use_sim=args.sim, include_cameras=True),
        "--teleop.type=so101_leader",
        f"--teleop.port={leader_port}",
        f"--teleop.id={cfg['leader']['id']}",
        f"--policy.path={args.policy_path}",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={dataset_root}",
        f"--dataset.single_task={args.task}",
        f"--dataset.num_episodes={args.episodes}",
        f"--dataset.episode_time_s={args.episode_time}",
        f"--dataset.reset_time_s={args.reset_time}",
        "--dataset.push_to_hub=false",
        f"--display_data={'true' if args.display else 'false'}",
    ]
    extra_env = {"SO101_SIM_VIEWER": "1"} if getattr(args, "viewer", False) else None
    return run_lerobot("lerobot-record", cli_args, dry_run=args.dry_run, extra_env=extra_env)


def cmd_sim_viewer(args: argparse.Namespace) -> int:
    py_exe = VENV_BIN / ("python.exe" if IS_WINDOWS else "python")
    scene = Path(args.scene) if args.scene else SIM_SCENE_XML
    cmd = [str(py_exe), "-m", "mujoco.viewer", f"--mjcf={scene}"]
    print("実行コマンド:")
    print(" ", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def cmd_paraballoon(args: argparse.Namespace) -> int:
    py_exe = VENV_BIN / ("python.exe" if IS_WINDOWS else "python")
    script = ROOT / "scripts" / "paraballoon_demo.py"
    cmd = [str(py_exe), str(script), f"--duration={args.duration}", f"--fps={args.fps}"]
    if args.viewer:
        cmd.append("--viewer")
    print("実行コマンド:")
    print(" ", " ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SO-101 Imitation Learning & Simulation CLI")
    parser.add_argument("--dry-run", action="store_true", help="コマンドを表示するだけで実行しない")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Leader または Follower のキャリブレーション")
    p_cal.add_argument("--role", choices=["leader", "follower"], required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    p_tel = sub.add_parser("teleop", help="テレオペレーション動作確認（実機または MuJoCo シミュレータ）")
    p_tel.add_argument("--display", action="store_true", help="カメラ映像・関節角を Rerun で表示する")
    p_tel.add_argument("--sim", action="store_true", help="実機 Follower の代わりに MuJoCo SO-101 シミュレータを動かす")
    p_tel.add_argument("--viewer", action="store_true", help="--sim 時に MuJoCo 3D ビューアも同時表示する")
    p_tel.add_argument("--fps", type=int, default=30)
    p_tel.set_defaults(func=cmd_teleop)

    p_rec = sub.add_parser("record", help="模倣学習データセットの録画（実機または MuJoCo シミュレータ）")
    p_rec.add_argument("--task", required=True, help="タスクの説明文 (例: 'Pick up the red cube')")
    p_rec.add_argument("--repo-id", default="local/so101_task1", help="データセット識別名")
    p_rec.add_argument("--episodes", type=int, default=20, help="録画エピソード数")
    p_rec.add_argument("--episode-time", type=float, default=30.0, help="1エピソードの秒数")
    p_rec.add_argument("--reset-time", type=float, default=10.0, help="リセット待機秒数")
    p_rec.add_argument("--fps", type=int, default=30)
    p_rec.add_argument("--no-camera", action="store_true", help="カメラを使わずに記録する")
    p_rec.add_argument("--display", action="store_true", default=True, help="Rerun で表示する")
    p_rec.add_argument("--sim", action="store_true", help="MuJoCo SO-101 シミュレータを Follower として録画する")
    p_rec.add_argument("--viewer", action="store_true", help="--sim 時に MuJoCo 3D ビューアも同時表示する")
    p_rec.set_defaults(func=cmd_record)

    p_trn = sub.add_parser("train", help="模倣学習モデルのトレーニング")
    p_trn.add_argument("--repo-id", default="local/so101_task1")
    p_trn.add_argument("--policy", default="act", choices=["act", "diffusion", "vqbet", "smolvla"])
    p_trn.add_argument("--steps", type=int, default=20000)
    p_trn.add_argument("--batch-size", type=int, default=4, help="RTX 3050 4GB 向けデフォルト: 4")
    p_trn.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p_trn.add_argument("--job-name", default=None)
    p_trn.set_defaults(func=cmd_train)

    p_evl = sub.add_parser("eval", help="学習済みモデルでの自律動作テスト（実機または MuJoCo シミュレータ）")
    p_evl.add_argument("--policy-path", required=True, help="pretrained_model ディレクトリのパス")
    p_evl.add_argument("--task", default="Pick up the red cube", help="タスクの説明文")
    p_evl.add_argument("--repo-id", default="local/eval_so101_task1")
    p_evl.add_argument("--episodes", type=int, default=5)
    p_evl.add_argument("--episode-time", type=float, default=30.0)
    p_evl.add_argument("--reset-time", type=float, default=10.0)
    p_evl.add_argument("--display", action="store_true", default=True)
    p_evl.add_argument("--sim", action="store_true", help="MuJoCo SO-101 シミュレータ上で評価する")
    p_evl.add_argument("--with-leader", action="store_true", help="--sim 時も lerobot-record 経由で Leader と併用する")
    p_evl.add_argument("--viewer", action="store_true", help="--sim 時に MuJoCo 3D ビューアも同時表示する")
    p_evl.set_defaults(func=cmd_eval)

    p_sim = sub.add_parser("sim-viewer", help="SO-101 MuJoCo 3D ビューアを単体起動する")
    p_sim.add_argument("--scene", default=None, help="MJCF シーン XML パス（省略時は scene_tabletop.xml）")
    p_sim.set_defaults(func=cmd_sim_viewer)

    p_pb = sub.add_parser("paraballoon", help="10台の SO-101 によるパラバルーン演目シミュレーションを実行する")
    p_pb.add_argument("--viewer", action="store_true", help="MuJoCo 3D インタラクティブビューアを表示する")
    p_pb.add_argument("--duration", type=float, default=17.5, help="演目シミュレーション秒数")
    p_pb.add_argument("--fps", type=int, default=30, help="フレームレート (FPS)")
    p_pb.set_defaults(func=cmd_paraballoon)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
