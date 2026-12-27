"""SO-101 6軸把持評価 (GraspEvaluator) 監視付きリアルタイム模倣学習＆MuJoCoライブ推論。

6つの把持品質評価軸:
  ① 整列 (Align, /15点): 降下完了時の爪ポケット中心とキューブ中心のアライメント
  ② 両爪対向力 (Bilateral, /25点): 固定爪・可動爪の両方が同時に1.5N以上の対向法線力で挟んでいる割合
  ③ ポケット深さ (PocketDepth, /15点): 爪先引っ掛けではなくポケット奥で保持できているか
  ④ リフト保持 (LiftHold, /15点): 高さ6cm以上への持ち上げと安定保持
  ⑤ 水平搬送保持 (TransportHold, /15点): ゴール上空への水平旋回中にスリップ落下しないか
  ⑥ ゴール配置 (GoalPlace, /15点): リリース後に緑ゴールパッド中心(誤差<=3.5cm)へ静止配置できたか
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import threading
import time
from pathlib import Path

if (
    sys.platform.startswith("linux")
    and "MUJOCO_GL" not in os.environ
    and os.environ.get("SO101_SIM_VIEWER", "0") not in ("1", "true", "True")
    and "--viewer" not in sys.argv
):
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.sim_demo import build_pick_and_place_trajectory
from sim.so101_mujoco.env import SO101TabletopMuJoCoEnv
from sim.so101_mujoco.evaluator import GraspEvaluator

CHUNK_SIZE = 10
# 6(q_norm) + 3(grip_pos) + 3(init_cube_pos) + 3(goal_pos) + 3(cube_pos - grip_pos) + 1(phase_progress) = 19
OBS_DIM = 19
ACT_DIM = 6

AXIS_TO_PHASES: dict[str, set[str]] = {
    "align": {"approach", "descend"},
    "bilateral": {"descend", "grasp"},
    "pocket_depth": {"descend", "grasp"},
    "lift": {"grasp", "lift"},
    "transport": {"lift", "transport"},
    "goal_place": {"transport", "place", "release", "retract"},
}


def extract_policy_obs(
    env: SO101TabletopMuJoCoEnv,
    init_cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    step_idx: int,
    total_steps: int,
) -> np.ndarray:
    """現在の関節角・手先座標・初期キューブ位置・ゴール位置・現在相対位置・進行度から 19 次元特徴量を構築する。"""
    d = env.data
    q_norm = env.rad_to_rad_norm if hasattr(env, "rad_to_rad_norm") else env.rad_to_norm(d.qpos[env._joint_qpos_Indices]) / 100.0
    grip_pos = d.site_xpos[env._grip_site_id].copy()
    cube_pos = d.xpos[env._cube_body_id].copy()
    rel_init = (init_cube_pos - grip_pos) * 4.0
    phase = np.array([min(1.0, step_idx / max(1, total_steps - 1))], dtype=np.float32)
    return np.concatenate([q_norm, grip_pos, init_cube_pos, goal_pos, rel_init, phase]).astype(np.float32)


class ActionChunkingPolicy(nn.Module):
    """ACT (Action Chunking + Temporal Ensembling) チャンク予測ネットワーク。"""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, chunk_size: int = CHUNK_SIZE) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, chunk_size * act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs)
        return out.view(-1, self.chunk_size, self.act_dim)


def rollout_expert_episode(
    env: SO101TabletopMuJoCoEnv,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """指定シードでエキスパート軌道を生成・実行し、(obs, chunk, phase) リストを返す。"""
    env.reset(seed=seed)
    init_cube_pos = env.data.xpos[env._cube_body_id].copy()
    goal_pos = env.data.site_xpos[env._goal_site_id].copy()
    traj = build_pick_and_place_trajectory(env)
    phases = [p for p, _ in traj]
    actions = np.array([a for _, a in traj], dtype=np.float32) / 100.0
    T = len(actions)

    obs_ep: list[np.ndarray] = []
    chunk_ep: list[np.ndarray] = []
    for t in range(T):
        obs_vec = extract_policy_obs(env, init_cube_pos, goal_pos, t, T)
        idxs = [min(T - 1, t + k) for k in range(CHUNK_SIZE)]
        obs_ep.append(obs_vec)
        chunk_ep.append(actions[idxs])
        env.step(actions[t] * 100.0)
    return obs_ep, chunk_ep, phases


def run_live_train_and_sim(
    show_viewer: bool = True,
    max_episodes: int = 0,
    demo_count: int = 20,
) -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "outputs" / "train" / "live_act_chunking"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [1/3] 水平対向ピンチ把持のエキスパート軌道を生成・検証中 ({demo_count} エピソード)... ===", flush=True)
    helper_env = SO101TabletopMuJoCoEnv(cameras=(), show_viewer=False)
    obs_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    phase_list: list[str] = []

    for i in range(demo_count):
        o_ep, c_ep, p_ep = rollout_expert_episode(helper_env, seed=100 + i)
        obs_list.extend(o_ep)
        chunk_list.extend(c_ep)
        phase_list.extend(p_ep)

    print(f"  -> {len(obs_list)} ステップ分のチャンク学習データを構築完了 (device={device})", flush=True)

    policy = ActionChunkingPolicy().to(device)
    inference_policy = ActionChunkingPolicy().to("cpu")
    inference_policy.load_state_dict(copy.deepcopy(policy.state_dict()))
    inference_policy.eval()

    lock = threading.Lock()
    state = {
        "step": 0,
        "loss": 1.0,
        "running": True,
        "training_enabled": False,
        "focus_axis": "none",
    }

    def trainer_loop() -> None:
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1.2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8000, eta_min=1.5e-4)
        loss_fn = nn.SmoothL1Loss()

        while state["running"]:
            if not state["training_enabled"]:
                time.sleep(0.05)
                continue

            with lock:
                x_all = torch.from_numpy(np.stack(obs_list, axis=0)).to(device)
                y_all = torch.from_numpy(np.stack(chunk_list, axis=0)).to(device)
                cur_phases = list(phase_list)
                focus_axis = str(state["focus_axis"])

            n = x_all.shape[0]
            # 6軸監視で弱点と診断されたフェーズのサンプル重みを 3.0 倍に引き上げる適応カリキュラム
            focus_phases = AXIS_TO_PHASES.get(focus_axis, set())
            weights_np = np.array(
                [3.0 if p in focus_phases else 1.0 for p in cur_phases],
                dtype=np.float32,
            )
            probs_t = torch.from_numpy(weights_np / weights_np.sum()).to(device)

            batch_iters = 4 if state["step"] < 40 else 12
            for _ in range(batch_iters):
                if not state["running"]:
                    break
                idx = torch.multinomial(probs_t, min(128, n), replacement=True)
                pred = policy(x_all[idx])
                loss = loss_fn(pred, y_all[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                state["step"] += 1
                state["loss"] = float(loss.item())

            with lock:
                inference_policy.load_state_dict(
                    {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                )
            if state["step"] % 200 == 0:
                torch.save(policy.state_dict(), out_dir / "policy_latest.pt")
            time.sleep(0.06 if state["step"] < 40 else 0.02)

    trainer = threading.Thread(target=trainer_loop, daemon=True)
    trainer.start()

    print("=== [2/3] 6軸把持評価 (GraspEvaluator) 監視付きで MuJoCo ライブ学習＆推論を開始します ===", flush=True)
    env = SO101TabletopMuJoCoEnv(cameras=(), show_viewer=show_viewer)
    evaluator = GraspEvaluator(env.model)
    ep = 0
    strict_pass_count = 0

    try:
        while True:
            ep += 1
            env.reset(seed=ep)
            evaluator.reset()
            init_cube_pos = env.data.xpos[env._cube_body_id].copy()
            goal_pos = env.data.site_xpos[env._goal_site_id].copy()

            # Compute phase schedule from reference trajectory length
            ref_traj = build_pick_and_place_trajectory(env)
            ref_phases = [p for p, _ in ref_traj]
            T = len(ref_phases)

            untrained_demo = ep == 1 and state["step"] == 0
            total_steps = 60 if untrained_demo else T
            chunk_buffer: list[list[np.ndarray]] = [[] for _ in range(total_steps + CHUNK_SIZE)]

            with lock:
                local_policy = copy.deepcopy(inference_policy)
                cur_step = state["step"]
                cur_loss = state["loss"]
                focus = state["focus_axis"]

            mode_label = (
                "未学習ポリシー (Step 0)"
                if untrained_demo
                else f"学習中ポリシー (Train Step={cur_step}, Loss={cur_loss:.5f}, 重点強化軸={focus})"
            )
            print(f"\n[Rollout Episode {ep}] {mode_label}", flush=True)

            dt = 1.0 / env.fps
            for t in range(total_steps):
                if show_viewer and env._viewer is not None and not env._viewer.is_running():
                    print("MuJoCo ビューアが閉じられました。終了します。", flush=True)
                    state["running"] = False
                    return 0

                t0 = time.perf_counter()
                obs_vec = extract_policy_obs(env, init_cube_pos, goal_pos, t, T)

                if not untrained_demo and t % 15 == 0:
                    with lock:
                        local_policy.load_state_dict(inference_policy.state_dict())

                with torch.no_grad():
                    obs_t = torch.from_numpy(obs_vec).unsqueeze(0)
                    pred_chunk = local_policy(obs_t).squeeze(0).numpy()

                for k in range(CHUNK_SIZE):
                    chunk_buffer[t + k].append(pred_chunk[k])

                candidates = np.stack(chunk_buffer[t], axis=0)
                weights = np.exp(-0.15 * np.arange(len(candidates) - 1, -1, -1, dtype=np.float32))
                weights /= weights.sum()
                act_norm_01 = (candidates * weights[:, None]).sum(axis=0)
                action = np.clip(act_norm_01 * 100.0, env.action_space.low, env.action_space.high)

                env.step(action)
                evaluator.record_step(env.data, ref_phases[min(t, T - 1)])

                if show_viewer:
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt:
                        time.sleep(dt - elapsed)

            report = evaluator.evaluate_episode()
            if report.strict_success:
                strict_pass_count += 1
            print(f"  {report.format_summary()}", flush=True)
            print(
                f"  [監視統計] 厳格合格数: {strict_pass_count}/{ep} | 現在 Train Step={state['step']} (Loss={state['loss']:.5f})",
                flush=True,
            )

            # Active Supervisor: 不合格だった場合は弱点軸を特定し、該当シードのエキスパート軌道を DAgger 追加！
            if not report.strict_success:
                o_dag, c_dag, p_dag = rollout_expert_episode(helper_env, seed=ep)
                with lock:
                    state["focus_axis"] = report.weakest_axis
                    obs_list.extend(o_dag)
                    chunk_list.extend(c_dag)
                    phase_list.extend(p_dag)
                print(
                    f"  [Supervisor 介入] 課題軸 '{report.weakest_axis}' の重点サンプリング(3x)を設定 ＆ シード {ep} の矯正軌道({len(o_dag)}step)をDAgger追加しました。",
                    flush=True,
                )
            else:
                with lock:
                    state["focus_axis"] = "none"

            if not state["training_enabled"]:
                print("  >>> バックグラウンドでのリアルタイムニューラルネットワーク学習を開始しました！ <<<", flush=True)
                state["training_enabled"] = True
                time.sleep(0.5)
            else:
                time.sleep(0.5)

            if max_episodes > 0 and ep >= max_episodes:
                break
    finally:
        state["running"] = False
        trainer.join(timeout=2.0)
        torch.save(policy.state_dict(), out_dir / "policy_latest.pt")
        helper_env.close()
        env.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 6-Axis Monitored Live Imitation Learning")
    parser.add_argument("--viewer", action="store_true", help="MuJoCo 3D ビューアでリアルタイム表示する")
    parser.add_argument("--episodes", type=int, default=0, help="実行エピソード数（0=無制限ループ）")
    parser.add_argument("--demos", type=int, default=20, help="初期エキスパートデモ数")
    args = parser.parse_args()
    return run_live_train_and_sim(
        show_viewer=args.viewer,
        max_episodes=args.episodes,
        demo_count=args.demos,
    )


if __name__ == "__main__":
    raise SystemExit(main())
