"""SO-101 MuJoCo シミュレーション動作確認・IK ピック＆プレースデモ・合成データセット生成スクリプト。"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

if (
    sys.platform.startswith("linux")
    and "MUJOCO_GL" not in os.environ
    and os.environ.get("SO101_SIM_VIEWER", "0") not in ("1", "true", "True")
    and "--viewer" not in sys.argv
):
    os.environ["MUJOCO_GL"] = "egl"

import av
import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.so101_mujoco.env import MOTOR_NAMES, SO101TabletopMuJoCoEnv


def solve_ik(
    env: SO101TabletopMuJoCoEnv,
    target_pos: np.ndarray,
    wrist_roll_norm: float = 54.5,
    gripper_norm: float = 65.0,
) -> np.ndarray:
    """指定した 3D 座標へ gripperframe を水平姿勢で到達させる正規化関節角 [-100,100]/[0,100] を計算する。"""
    m, d = env.model, env.data
    site_id = env._grip_site_id
    q_save = d.qpos.copy()
    d.qpos[:4] = [0.0, -0.2, 0.5, 0.4]
    d.qpos[4] = env.norm_to_rad([0, 0, 0, 0, wrist_roll_norm, 0])[4]
    for _ in range(100):
        mujoco.mj_forward(m, d)
        err = target_pos - d.site_xpos[site_id]
        if np.linalg.norm(err) < 5e-4:
            break
        jacp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jacp, None, site_id)
        J = jacp[:, :4]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
        d.qpos[:4] += 0.5 * dq
        for i in range(4):
            d.qpos[i] = np.clip(d.qpos[i], m.jnt_range[i, 0], m.jnt_range[i, 1])
    res_norm = env.rad_to_norm(d.qpos[:6])
    res_norm[4] = wrist_roll_norm
    res_norm[5] = gripper_norm
    d.qpos[:] = q_save
    mujoco.mj_forward(m, d)
    return res_norm


def build_pick_and_place_trajectory(env: SO101TabletopMuJoCoEnv) -> list[tuple[str, np.ndarray]]:
    """現在の赤いキューブ位置から目標緑パッドへの水平両爪ピンチ把持＆プレース軌道を生成する。"""
    d = env.data
    cube_p = d.xpos[env._cube_body_id].copy()
    goal_p = d.site_xpos[env._goal_site_id].copy()

    home = d.qpos[env._joint_qpos_Indices].copy()
    home_norm = env.rad_to_norm(home)

    rad_xy = cube_p[:2] / max(1e-6, float(np.linalg.norm(cube_p[:2])))
    perp_xy = np.array([-rad_xy[1], rad_xy[0], 0.0])

    # wrist_roll=54.5 (+90 deg): 固定爪(-perp_xy側)と可動爪(+perp_xy側)でキューブを左右から水平対向ピンチする
    offset_open = -0.008 * perp_xy + np.array([0.0, 0.0, 0.005])
    offset_pinch = -0.002 * perp_xy + np.array([0.0, 0.0, 0.005])

    above = solve_ik(env, cube_p + offset_open + np.array([0.0, 0.0, 0.06]), 54.5, 65.0)
    descend = solve_ik(env, cube_p + offset_open, 54.5, 65.0)
    pinch = solve_ik(env, cube_p + offset_pinch, 54.5, 0.0)
    lift = solve_ik(env, cube_p + offset_pinch + np.array([0.0, 0.0, 0.08]), 54.5, 0.0)
    move_goal = solve_ik(env, goal_p + np.array([0.0, 0.0, 0.08]), 54.5, 0.0)
    lower_goal = solve_ik(env, goal_p + np.array([0.0, 0.0, 0.020]), 54.5, 0.0)
    release = lower_goal.copy()
    release[5] = 65.0
    retract = solve_ik(env, goal_p + np.array([0.0, 0.0, 0.07]), 54.5, 65.0)

    def interp(a: np.ndarray, b: np.ndarray, n: int, phase: str) -> list[tuple[str, np.ndarray]]:
        return [(phase, (1.0 - t) * a + t * b) for t in np.linspace(0.0, 1.0, n, endpoint=True)]

    steps: list[tuple[str, np.ndarray]] = []
    steps.extend(interp(home_norm, above, 15, "approach"))
    steps.extend(interp(above, descend, 18, "descend"))
    steps.extend(interp(descend, pinch, 18, "grasp"))
    steps.extend([("grasp", pinch.copy()) for _ in range(8)])
    steps.extend(interp(pinch, lift, 20, "lift"))
    steps.extend(interp(lift, move_goal, 28, "transport"))
    steps.extend(interp(move_goal, lower_goal, 15, "place"))
    steps.extend(interp(lower_goal, release, 12, "release"))
    steps.extend(interp(release, retract, 10, "retract"))
    return steps


def save_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    container = av.open(str(out_path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    for frame in frames:
        av_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(av_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def run_pick_place_demo(show_viewer: bool = False, seed: int = 0) -> int:
    out_dir = ROOT / "outputs" / "sim"
    out_dir.mkdir(parents=True, exist_ok=True)

    cameras = () if show_viewer else ("front", "wrist")
    env = SO101TabletopMuJoCoEnv(cameras=cameras, show_viewer=show_viewer)
    ep = 0
    try:
        while True:
            obs, info = env.reset(seed=seed + ep)
            traj = build_pick_and_place_trajectory(env)
            video_frames: list[np.ndarray] = []
            key_frames: dict[str, np.ndarray] = {}
            max_cube_z = info["metrics"]["cube_z"]
            dt = 1.0 / env.fps

            print(f"[Episode {ep + 1}] SO-101 ピック＆プレース開始 (steps={len(traj)})...", flush=True)
            for phase, action in traj:
                if show_viewer and env._viewer is not None and not env._viewer.is_running():
                    print("MuJoCo ビューアが閉じられました。終了します。", flush=True)
                    return 0
                t0 = time.perf_counter()
                obs, reward, terminated, truncated, info = env.step(action)
                max_cube_z = max(max_cube_z, info["metrics"]["cube_z"])
                if not show_viewer:
                    combined_h = np.concatenate(
                        [obs["pixels"]["front"], obs["pixels"]["wrist"]], axis=1
                    )
                    video_frames.append(combined_h)
                    if phase in ("approach", "grasp", "lift", "release"):
                        key_frames[phase] = np.concatenate(
                            [obs["pixels"]["front"], obs["pixels"]["wrist"]], axis=0
                        )
                else:
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt:
                        time.sleep(dt - elapsed)

            print(
                f"  -> 完了: 最大持ち上げ高さ={max_cube_z:.4f}m, ゴール距離={info['metrics']['dist_cube_goal']:.4f}m",
                flush=True,
            )

            if not show_viewer:
                mp4_path = out_dir / "so101_pick_place.mp4"
                strip_path = out_dir / "so101_pick_place_strip.png"
                save_mp4(video_frames, mp4_path, fps=env.fps)
                if key_frames:
                    strip = np.concatenate(
                        [
                            key_frames[k]
                            for k in ("approach", "grasp", "lift", "release")
                            if k in key_frames
                        ],
                        axis=1,
                    )
                    Image.fromarray(strip).save(strip_path)
                print(f"  Saved video: {mp4_path}")
                print(f"  Saved strip: {strip_path}")
                break

            ep += 1
            time.sleep(1.0)
    finally:
        env.close()
    return 0


def record_sim_dataset(
    repo_id: str = "local/so101_sim_demo",
    episodes: int = 2,
    show_viewer: bool = False,
) -> int:
    """MuJoCo SimRobot 上で自動ピック＆プレース軌道を LeRobotDataset として記録する。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.envs.configs import HubEnvConfig
    from lerobot.robots.sim_robot import SimRobot, SimRobotConfig

    dataset_root = ROOT / "data" / repo_id.replace("/", "_")
    if dataset_root.exists():
        shutil.rmtree(dataset_root)

    env_cfg = HubEnvConfig(
        hub_path=str(ROOT / "sim" / "so101_mujoco"),
        trust_remote_code=True,
        make_env_kwargs={"show_viewer": show_viewer},
    )
    robot = SimRobot(SimRobotConfig(env=env_cfg))
    robot.connect()

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": list(MOTOR_NAMES),
        },
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": list(MOTOR_NAMES),
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (480, 640, 3),
            "names": ["height", "width", "channels"],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,
        root=dataset_root,
        robot_type=robot.robot_type,
        features=features,
        use_videos=True,
    )

    # Access underlying SO101TabletopMuJoCoEnv for IK trajectory generation
    raw_env: SO101TabletopMuJoCoEnv = robot._env._envs[0].unwrapped

    for ep in range(episodes):
        robot.start_episode(seed=ep)
        traj = build_pick_and_place_trajectory(raw_env)
        for _, action_vec in traj:
            obs = robot.get_observation()
            action_dict = {name: float(val) for name, val in zip(MOTOR_NAMES, action_vec)}
            robot.send_action(action_dict)
            frame = {
                "observation.state": np.array([obs[name] for name in MOTOR_NAMES], dtype=np.float32),
                "action": np.array(action_vec, dtype=np.float32),
                "observation.images.wrist": obs["wrist"],
                "task": "Pick up the red cube",
            }
            dataset.add_frame(frame)
        dataset.save_episode()
        print(f"  Recorded episode {ep + 1}/{episodes} ({len(traj)} frames)")

    dataset.finalize()
    robot.disconnect()
    print(f"=== Saved LeRobot dataset to {dataset_root} ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 MuJoCo Simulation Demo & Dataset Generator")
    parser.add_argument(
        "--mode",
        choices=["pick-place", "record-dataset"],
        default="pick-place",
        help="pick-place: デモ軌道実行＆動画保存 / record-dataset: LeRobot学習用データセット生成",
    )
    parser.add_argument("--viewer", action="store_true", help="MuJoCo 3D ビューアを表示する")
    parser.add_argument("--episodes", type=int, default=2, help="record-dataset 時のエピソード数")
    parser.add_argument("--repo-id", default="local/so101_sim_demo", help="データセット repo_id")
    args = parser.parse_args()

    if args.mode == "pick-place":
        return run_pick_place_demo(show_viewer=args.viewer)
    return record_sim_dataset(repo_id=args.repo_id, episodes=args.episodes, show_viewer=args.viewer)


if __name__ == "__main__":
    raise SystemExit(main())
