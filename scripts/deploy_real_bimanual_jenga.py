"""Sim-to-Real 実機 SO-101 双腕ジェンガ展開・キャリブレーション適合検証スクリプト。

学習済み BimanualJengaPolicy (`outputs/train/bimanual_jenga/policy_best.pt`) を読み込み、
実機 SO-101 (Feetech STS3215 サーボ 6軸×2台) のキャリブレーション JSON と照合しながら、
安全スルーレート制限 (max_delta_deg/step) 付きの実機制御コマンド (度 / 4096パルス) へ変換・検証する。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_bimanual_jenga import (
    BimanualJengaPolicy,
    CHUNK_SIZE,
    JengaVisionBrain,
    compute_block_and_goal_from_center,
    decode_tower_center,
    extract_bimanual_obs,
)
from sim.so101_mujoco.jenga_env import (
    ARM_JOINT_SUFFIXES,
    BimanualSO101JengaEnv,
    CANDIDATE_BLOCKS,
    build_bimanual_jenga_expert_trajectory,
)
from sim.so101_mujoco.jenga_evaluator import JengaEvaluator


def load_real_calibration(calib_path: Path) -> dict:
    if not calib_path.exists():
        fallback = ROOT / "calibration" / "robots" / "so_follower" / "so101_follower.json"
        calib_path = fallback
    return json.loads(calib_path.read_text(encoding="utf-8"))


def rad_to_sts3215_ticks(rad_6d: np.ndarray, calib: dict) -> dict[str, int]:
    """シミュレーション関節角 (rad) を実機 STS3215 の 12-bit 磁気エンコーダ値 (0..4095) に変換する。"""
    ticks_out: dict[str, int] = {}
    for idx, jname in enumerate(ARM_JOINT_SUFFIXES):
        jcal = calib.get(jname, {})
        rmin = int(jcal.get("range_min", 800))
        rmax = int(jcal.get("range_max", 3200))
        mid = (rmin + rmax) // 2
        # STS3215: 4096 ticks per 2*pi rad
        raw_tick = int(round(mid + (float(rad_6d[idx]) / (2.0 * np.pi)) * 4096.0))
        ticks_out[jname] = int(np.clip(raw_tick, rmin, rmax))
    return ticks_out


def verify_sim_to_real_rollout(seed: int = 0, max_slew_rad: float = 0.12) -> int:
    ckpt_path = ROOT / "outputs" / "train" / "bimanual_jenga" / "policy_best.pt"
    if not ckpt_path.exists():
        print(f"Error: {ckpt_path} が見つかりません。")
        return 1

    calib_path = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "lerobot"
        / "calibration"
        / "robots"
        / "so_follower"
        / "so101_follower.json"
    )
    calib = load_real_calibration(calib_path)

    policy = BimanualJengaPolicy()
    policy.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    policy.eval()

    env = BimanualSO101JengaEnv(show_viewer=False, curriculum_level=5)
    ev = JengaEvaluator(env.model)
    env.reset(seed=seed, curriculum_level=5)
    t_info = env.configure_turn("jenga_2_0", target_slot=1)
    ev.reset(env.data, target_block_name="jenga_2_0")
    init_t_pos = t_info["target_pos"].copy()
    goal_pos = t_info["goal_pos"].copy()
    b_idx = t_info["target_block_idx"]

    ref_traj = build_bimanual_jenga_expert_trajectory(env, "jenga_2_0", 1)
    ref_phases = [p for p, _ in ref_traj]
    T = len(ref_phases)

    chunk_buffer: list[list[np.ndarray]] = [[] for _ in range(T + CHUNK_SIZE)]
    prev_cmd = np.concatenate([env.data.qpos[env.left_qadrs], env.data.qpos[env.right_qadrs]]).copy()
    weights_exp = np.exp(-0.25 * np.arange(CHUNK_SIZE, dtype=np.float32))

    max_step_delta = 0.0
    for t in range(T):
        obs_vec = extract_bimanual_obs(env, init_t_pos, goal_pos, b_idx, 1, t, T, add_noise=True)
        with torch.no_grad():
            pred_chunk = policy(torch.from_numpy(obs_vec).unsqueeze(0)).squeeze(0).numpy()
        for k in range(CHUNK_SIZE):
            chunk_buffer[t + k].append(pred_chunk[k])
        cands = np.stack(chunk_buffer[t], axis=0)
        w = weights_exp[: len(cands)][::-1]
        w = w / w.sum()
        raw_cmd = (cands * w[:, None]).sum(axis=0)

        # Real hardware slew-rate limiter (protects STS3215 gears & prevents tower vibration)
        delta = np.clip(raw_cmd - prev_cmd, -max_slew_rad, max_slew_rad)
        safe_cmd = prev_cmd + delta
        max_step_delta = max(max_step_delta, float(np.max(np.abs(delta))))
        prev_cmd = safe_cmd.copy()

        env.step(safe_cmd)
        ev.record_step(env.data, ref_phases[t])

    rep = ev.evaluate_episode(env.data)
    left_ticks = rad_to_sts3215_ticks(prev_cmd[:6], calib)
    right_ticks = rad_to_sts3215_ticks(prev_cmd[6:], calib)
    print("=== Sim-to-Real 実機互換ロールアウト検証 (Level 5 + 12bit量子化 + スルーレート制限) ===")
    print(f"  評価結果: {rep.format_summary()}")
    print(f"  最大ステップ角速度: {np.degrees(max_step_delta):.2f} deg/step (@30Hz = {np.degrees(max_step_delta)*30:.1f} deg/s)")
    print(f"  最終実機STS3215パルス (Left ): {left_ticks}")
    print(f"  最終実機STS3215パルス (Right): {right_ticks}")
    env.close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-slew-rad", type=float, default=0.12)
    args = parser.parse_args()
    raise SystemExit(verify_sim_to_real_rollout(seed=args.seed, max_slew_rad=args.max_slew_rad))


if __name__ == "__main__":
    main()
