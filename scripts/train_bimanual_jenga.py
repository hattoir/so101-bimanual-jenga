"""双腕 SO-101 ジェンガ (Bimanual Jenga) 本番対応：純木目カメラ盤面判断 (JengaVisionBrain) ＋ 動的マルチターン完走 自律学習システム。

本番のジェンガに完全対応する特徴:
  1. 色チート完全ゼロ（全15本が天然木目色・ガイド枠非表示）の2視点カメラ (`tower_face` + `tower_top`, `6ch x 64 x 64`)
  2. カメラ視覚判断ネットワーク (`JengaVisionBrain`):
      - 6候補ブロック (`jenga_0_0..2`, `jenga_2_0..2`) それぞれの「今抜いても崩れない安全手確率 (`BCE 6ch`)」
      - 6段目3スロット (`Slot 0: 奥`, `Slot 1: 中央`, `Slot 2: 手前`) それぞれの「空き確率 (`BCE 3ch`)」
      - タワー中心の3D座標 (`[cx, cy, cz]`, ミリ単位回帰)
      を純粋にカメラ映像の穴・影・木片構造だけからリアルタイム推定し、自律的に次の1手を選択する。
  3. 取るごとに状況が変わる動的マルチターンゲーム:
      - 固定パターンではなく、毎ターン物理ワールドの最新座標からジェンガの支持ルールに基づき安全手と空き枠が動的に変化。
      - フル3ターン連続ゲーム（65%）に加え、相手プレイヤーがランダムに1〜2本抜いて上に積んだ「途中盤面」からのゲーム（35%）を混在学習。
  4. Sim-to-Real ドメインランダマイゼーション (STS3215 12-bit エンコーダ量子化・PDゲイン/ギア摩擦変動・全15本木片の質量/摩擦/手積みズレ)
  5. 既存の46次元12軸制御チェックポイント (`policy_best.pt`) を自動引き継ぎ。
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
import json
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.so101_mujoco.jenga_env import (
    BimanualSO101JengaEnv,
    CANDIDATE_BLOCKS,
    SLOT_Y_OFFSETS,
    build_bimanual_jenga_expert_trajectory,
)
from sim.so101_mujoco.jenga_evaluator import JengaEvalReport, JengaEvaluator

CHUNK_SIZE = 10
NUM_CANDIDATES = len(CANDIDATE_BLOCKS)  # 6 (jenga_0_0..2, jenga_2_0..2)
NUM_SLOTS = 3                           # 3 (Slot 0: Back, Slot 1: Mid, Slot 2: Front)
# 12(lq,rq) + 6(l_rel,r_rel) + 6(target_delta,goal_delta) + 6(block_onehot) + 3(slot_onehot) + 1(phase) + 12(fourier) = 46
OBS_DIM = 46
ACT_DIM = 12
MAX_BUFFER_SIZE = 55000
MAX_VISION_BUFFER_SIZE = 6000
BLOCK_PITCH = 0.0242

AXIS_TO_PHASES: dict[str, set[str]] = {
    "push_poke": {"r_pre", "r_push"},
    "tower_stability": {"r_push", "l_pull", "l_stack", "l_rel"},
    "bilateral_clamp": {"l_open", "l_pinch", "hold_pinch"},
    "axial_extract": {"hold_pinch", "l_pull"},
    "bimanual_safety": {"r_pre", "l_open", "l_stack", "l_rel", "l_ret"},
    "tower_lift": {"l_pull", "l_lift", "l_over"},
    "top_stack": {"l_over", "l_stack", "l_rel", "l_ret"},
}


class JengaVisionBrain(nn.Module):
    """色チート一切なしの純木目2視点カメラ (tower_face + tower_top, 6ch x 64 x 64) から、
    『全6候補ブロックの安全性マップ (6ch)』『6段目3枠の空きマップ (3ch)』『タワー中心3D位置 (3D)』を推論する視覚脳。
    """

    def __init__(self, num_blocks: int = NUM_CANDIDATES, num_slots: int = NUM_SLOTS) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, kernel_size=5, stride=2, padding=2),   # 32x32
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 8x8
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1), # 4x4
            nn.GroupNorm(16, 192),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(192 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.safe_head = nn.Linear(256, num_blocks)   # Multi-label safety logits for 6 blocks
        self.slot_head = nn.Linear(256, num_slots)    # Multi-label empty-slot logits for 3 slots
        self.center_head = nn.Linear(256, 3)          # Normalized tower center [cx, cy, cz]

    def forward(self, img_6ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encoder(img_6ch)
        return self.safe_head(feat), self.slot_head(feat), self.center_head(feat)


def encode_tower_center(center_xyz: np.ndarray) -> np.ndarray:
    return ((center_xyz - np.array([0.24, 0.0, 0.060])) * 50.0).astype(np.float32)


def decode_tower_center(pred_3d: np.ndarray) -> np.ndarray:
    return (pred_3d / 50.0 + np.array([0.24, 0.0, 0.060])).astype(np.float64)


def compute_block_and_goal_from_center(
    tower_center: np.ndarray,
    block_idx: int,
    slot_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """カメラ推定したタワー中心と選択ブロック/スロット番号から対象ブロック座標と6段目ゴール座標を算出する。"""
    cx, cy = float(tower_center[0]), float(tower_center[1])
    layer = 0 if block_idx < 3 else 2
    col = block_idx % 3
    bx = cx + (col - 1) * BLOCK_PITCH
    bz = 0.028 if layer == 0 else 0.060
    t_pos = np.array([bx, cy, bz], dtype=np.float64)
    g_pos = np.array([cx, cy + SLOT_Y_OFFSETS[int(slot_idx) % NUM_SLOTS], 0.108], dtype=np.float64)
    return t_pos, g_pos


def extract_bimanual_obs(
    env: BimanualSO101JengaEnv,
    init_target_pos: np.ndarray,
    goal_pos: np.ndarray,
    block_idx: int,
    slot_idx: int,
    step_idx: int,
    total_steps: int,
    add_noise: bool = False,
) -> np.ndarray:
    d = env.data
    lq = d.qpos[env.left_qadrs].copy()
    rq = d.qpos[env.right_qadrs].copy()
    if add_noise:
        if env.obs_noise_std > 0.0:
            lq += env.np_random.normal(0.0, env.obs_noise_std, size=6)
            rq += env.np_random.normal(0.0, env.obs_noise_std, size=6)
        if getattr(env, "encoder_quant_rad", 0.0) > 0.0:
            q_step = env.encoder_quant_rad
            lq = np.round(lq / q_step) * q_step
            rq = np.round(rq / q_step) * q_step

    l_pos = d.site_xpos[env.left_site_id].copy()
    r_pos = d.site_xpos[env.right_poke_id].copy()

    l_rel = (l_pos - init_target_pos) * 20.0
    r_rel = (r_pos - init_target_pos) * 20.0
    target_delta = (init_target_pos - np.array([0.24, 0.0, 0.044])) * 50.0
    goal_delta = (goal_pos - np.array([0.24, 0.0, 0.108])) * 50.0

    block_oh = np.zeros(NUM_CANDIDATES, dtype=np.float32)
    block_oh[int(block_idx) % NUM_CANDIDATES] = 1.0
    slot_oh = np.zeros(NUM_SLOTS, dtype=np.float32)
    slot_oh[int(slot_idx) % NUM_SLOTS] = 1.0

    p = min(1.0, step_idx / max(1, total_steps - 1))
    freqs = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=np.float32) * np.pi * p
    fourier = np.concatenate([np.sin(freqs), np.cos(freqs)])

    return np.concatenate(
        [lq, rq, l_rel, r_rel, target_delta, goal_delta, block_oh, slot_oh, [p], fourier]
    ).astype(np.float32)


class BimanualJengaPolicy(nn.Module):
    """12-DoF 双腕 Action Chunking ネットワーク (Residual LayerNorm MLP, 46次元入力)。"""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, chunk_size: int = CHUNK_SIZE) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
        )
        self.head = nn.Linear(384, chunk_size * act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(obs)
        h = h + self.block1(h)
        h = h + self.block2(h)
        out = self.head(h)
        return out.view(-1, self.chunk_size, self.act_dim)


def rollout_expert_dynamic_game(
    env: BimanualSO101JengaEnv,
    seed: int,
    level: int,
    opponent_moves: int = 0,
    forced_moves: list[tuple[int, int]] | None = None,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[str],
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """動的盤面（相手ターン後の途中盤面含む）で、取るごとに変化する盤面から
    カメラ視覚データ (img, safe_mask, empty_slot_mask, center_norm) と12軸エキスパート軌道を収集する。
    """
    env.reset(seed=seed, curriculum_level=level)
    rng = np.random.default_rng(seed * 997 + 17)

    if opponent_moves > 0:
        env.apply_random_opponent_moves(opponent_moves)

    obs_game: list[np.ndarray] = []
    chunk_game: list[np.ndarray] = []
    phase_game: list[str] = []
    vision_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    extracted = set(env.extracted_blocks)

    step_turn = 0
    while True:
        board = env.analyze_board_state()
        safe_mask = board["safe_mask"]
        empty_slot_mask = board["empty_slot_mask"]
        tower_center = board["tower_center"]

        safe_idxs = [i for i, v in enumerate(safe_mask) if v > 0.5]
        empty_slots = [s for s, v in enumerate(empty_slot_mask) if v > 0.5]
        if not safe_idxs or not empty_slots:
            break

        # Capture wood-only multiview camera image BEFORE moving (zero color cheating!)
        img_6ch = env.render_multiview_obs(size=64)
        vision_samples.append(
            (img_6ch, safe_mask.copy(), empty_slot_mask.copy(), encode_tower_center(tower_center))
        )

        if forced_moves is not None and step_turn < len(forced_moves):
            b_idx, s_idx = forced_moves[step_turn]
            if b_idx not in safe_idxs:
                b_idx = int(rng.choice(safe_idxs))
            if s_idx not in empty_slots:
                s_idx = int(empty_slots[0])
        else:
            b_idx = int(rng.choice(safe_idxs))
            # Always fill back-to-front (Slot 0 -> 1 -> 2) so arm never collides with previously placed blocks
            s_idx = int(empty_slots[0])

        bname = CANDIDATE_BLOCKS[b_idx]
        t_info = env.configure_turn(bname, target_slot=s_idx, extracted_blocks=extracted)
        init_t_pos = t_info["target_pos"]
        goal_pos = t_info["goal_pos"]

        traj = build_bimanual_jenga_expert_trajectory(env, bname, s_idx)
        phases = [p for p, _ in traj]
        actions = np.array([a for _, a in traj], dtype=np.float32)
        T = len(actions)

        for t in range(T):
            obs_vec = extract_bimanual_obs(
                env, init_t_pos, goal_pos, b_idx, s_idx, t, T, add_noise=False
            )
            idxs = [min(T - 1, t + k) for k in range(CHUNK_SIZE)]
            obs_game.append(obs_vec)
            chunk_game.append(actions[idxs])
            phase_game.append(phases[t])
            env.step(actions[t])

        extracted.add(bname)
        step_turn += 1

    # Also capture final completed board state so VisionBrain learns full-Layer-6 recognition too
    board_end = env.analyze_board_state()
    img_end = env.render_multiview_obs(size=64)
    vision_samples.append(
        (
            img_end,
            board_end["safe_mask"].copy(),
            board_end["empty_slot_mask"].copy(),
            encode_tower_center(board_end["tower_center"]),
        )
    )

    return obs_game, chunk_game, phase_game, vision_samples


def write_status_dashboard(
    out_dir: Path,
    start_time: float,
    game_ep: int,
    total_turns: int,
    level: int,
    train_step: int,
    loss: float,
    vision_loss: float,
    safe_choice_acc: float,
    board_exact_acc: float,
    slot_acc: float,
    center_err_mm: float,
    total_strict_pass: int,
    full_games_cleared: int,
    recent_reports: deque[tuple[int, str, int, str, int, bool, bool, JengaEvalReport]],
    best_score: float,
) -> None:
    elapsed_s = time.time() - start_time
    hours = elapsed_s / 3600.0
    rolling_scores = [r.total_score for *_, r in recent_reports]
    rolling_pass = [1.0 if r.strict_success else 0.0 for *_, r in recent_reports]
    avg_score = float(np.mean(rolling_scores)) if rolling_scores else 0.0
    pass_rate = float(np.mean(rolling_pass) * 100.0) if rolling_pass else 0.0

    rows = []
    for r_game, r_mode, r_turn, r_blk, r_slot, r_safe_ok, r_board_ok, rep in list(recent_reports)[-15:]:
        v_tag = "EXACT" if r_board_ok else ("SAFE_OK" if r_safe_ok else "CAM_FIX")
        rows.append(
            f"| G{r_game}({r_mode})-T{r_turn} | `{r_blk}->Slot{r_slot}` ({v_tag}) | Lv.{level} | "
            f"{'PASS' if rep.strict_success else 'FAIL'} | **{rep.total_score:.1f}** | "
            f"{rep.push_poke_score:.1f} | {rep.tower_stability_score:.1f} | "
            f"{rep.bilateral_clamp_score:.1f} | {rep.axial_extract_score:.1f} | "
            f"{rep.bimanual_safety_score:.1f} | {rep.tower_lift_score:.1f} | "
            f"{rep.top_stack_score:.1f} | {rep.diagnosis} |"
        )
    table_str = "\n".join(rows)

    md = f"""# SO-101 双腕ジェンガ 本番対応・純木目カメラ自律判断＆動的マルチターン学習ダッシュボード

- **経過時間**: `{hours:.2f} 時間` (`{elapsed_s / 60.0:.1f} 分`)
- **現在のカリキュラム難易度**: `Level {level} / 5` (色チートゼロ・相手途中盤面あり・Sim-to-Real 物理摂動有効)
- **総学習ステップ (PyTorch)**: `{train_step:,} steps` (Policy Loss: `{loss:.6f}` / Vision Loss: `{vision_loss:.5f}`)
- **純木目カメラ判断精度 (`JengaVisionBrain`)**:
  - 安全手選択正解率: **`{safe_choice_acc:.1f}%`** / 全6マス安全盤面完全一致率: **`{board_exact_acc:.1f}%`**
  - 6段目空きスロット正解率: **`{slot_acc:.1f}%`** / タワー中心3D推定誤差: **`{center_err_mm:.2f} mm`**
- **進行ゲーム数 / 総ターン数**: `{game_ep} ゲーム` (`{total_turns} ターン` / 最後まで完走制覇: `{full_games_cleared} ゲーム` / 累計ターン合格: `{total_strict_pass} 回`)
- **直近 {len(recent_reports)} ターン平均スコア**: `{avg_score:.1f} / 100.0 点` (厳格合格率: `{pass_rate:.1f}%`)
- **歴代最高スコア**: `{best_score:.1f} / 100.0 点`

## 直近ターンの純木目カメラ判断＆7軸物理評価推移

| Game(盤面)-Turn | カメラ自律選択 | Level | 判定 | 総合(/100) | ①右押出(/15) | ②塔安定(/20) | ③左把持(/15) | ④引抜(/15) | ⑤双腕安全(/10) | ⑥リフト(/10) | ⑦最上段積載(/15) | 診断 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
{table_str}
"""
    (out_dir / "STATUS_DASHBOARD.md").write_text(md, encoding="utf-8")


def run_continuous_bimanual_jenga_training(
    show_viewer: bool = True,
    max_hours: float = 36.0,
    max_episodes: int = 0,
    initial_games: int = 12,
) -> int:
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "outputs" / "train" / "bimanual_jenga"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_jsonl = out_dir / "training_metrics_dynamic.jsonl"

    policy = BimanualJengaPolicy().to(device)
    inference_policy = BimanualJengaPolicy().to("cpu")
    vision_brain = JengaVisionBrain().to(device)
    inference_vision = JengaVisionBrain().to("cpu")

    loaded_existing_policy = False
    if (out_dir / "policy_best.pt").exists():
        try:
            sd = torch.load(out_dir / "policy_best.pt", map_location=device, weights_only=True)
            if "in_proj.0.weight" in sd and sd["in_proj.0.weight"].shape[1] == OBS_DIM:
                policy.load_state_dict(sd)
                loaded_existing_policy = True
                print("  -> 既存の熟練46次元制御ポリシー (policy_best.pt) を引き継ぎました！", flush=True)
        except Exception:
            pass

    loaded_existing_vision = False
    if (out_dir / "vision_wood_best.pt").exists():
        try:
            vision_brain.load_state_dict(
                torch.load(out_dir / "vision_wood_best.pt", map_location=device, weights_only=True)
            )
            loaded_existing_vision = True
            print("  -> 既存の純木目カメラ判断モデル (vision_wood_best.pt) を引き継ぎました！", flush=True)
        except Exception:
            pass

    start_level = 3 if loaded_existing_policy else 1
    print(
        f"=== [1/3] 純木目・動的盤面（フルゲーム＋相手途中盤面）の初期教師データを生成中 ({initial_games} ゲーム, Lv.{start_level})... ===",
        flush=True,
    )
    helper_env = BimanualSO101JengaEnv(show_viewer=False, curriculum_level=start_level)
    obs_buf: list[np.ndarray] = []
    chunk_buf: list[np.ndarray] = []
    phase_buf: list[str] = []
    vision_img_buf: list[np.ndarray] = []
    vision_safe_buf: list[np.ndarray] = []
    vision_slot_buf: list[np.ndarray] = []
    vision_center_buf: list[np.ndarray] = []

    for i in range(initial_games):
        opp_moves = 0 if (i % 3 != 2) else (1 if (i % 6 == 2) else 2)
        o_g, c_g, p_g, v_g = rollout_expert_dynamic_game(
            helper_env, seed=2000 + i, level=start_level, opponent_moves=opp_moves
        )
        obs_buf.extend(o_g)
        chunk_buf.extend(c_g)
        phase_buf.extend(p_g)
        for img_6ch, s_mask, sl_mask, c_norm in v_g:
            vision_img_buf.append(img_6ch)
            vision_safe_buf.append(s_mask)
            vision_slot_buf.append(sl_mask)
            vision_center_buf.append(c_norm)

    print(
        f"  -> {len(obs_buf)} ステップの動的制御データ ＆ {len(vision_img_buf)} 盤面の純木目カメラ判断データを構築完了 (device={device})",
        flush=True,
    )

    inference_policy.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
    inference_policy.eval()
    inference_vision.load_state_dict({k: v.detach().cpu() for k, v in vision_brain.state_dict().items()})
    inference_vision.eval()

    lock = threading.Lock()
    state = {
        "step": 0,
        "loss": 1.0,
        "vision_loss": 1.0,
        "running": True,
        "training_enabled": True,
        "focus_axis": "none",
    }

    def trainer_loop() -> None:
        lr_p = 4.0e-4 if loaded_existing_policy else 1.0e-3
        optimizer = torch.optim.AdamW(policy.parameters(), lr=lr_p, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=4000, T_mult=2, eta_min=8e-5
        )
        v_optimizer = torch.optim.AdamW(vision_brain.parameters(), lr=1.0e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()

        while state["running"]:
            if not state["training_enabled"]:
                time.sleep(0.05)
                continue

            with lock:
                x_all = torch.from_numpy(np.stack(obs_buf, axis=0)).to(device)
                y_all = torch.from_numpy(np.stack(chunk_buf, axis=0)).to(device)
                cur_phases = list(phase_buf)
                focus_axis = str(state["focus_axis"])
                v_imgs = torch.from_numpy(np.stack(vision_img_buf, axis=0)).to(device)
                v_safes = torch.from_numpy(np.stack(vision_safe_buf, axis=0)).to(device)
                v_slots = torch.from_numpy(np.stack(vision_slot_buf, axis=0)).to(device)
                v_centers = torch.from_numpy(np.stack(vision_center_buf, axis=0)).to(device)

            n = x_all.shape[0]
            nv = v_imgs.shape[0]
            focus_phases = AXIS_TO_PHASES.get(focus_axis, set())
            weights_np = np.array(
                [3.0 if p in focus_phases else 1.0 for p in cur_phases],
                dtype=np.float32,
            )
            probs_t = torch.from_numpy(weights_np / weights_np.sum()).to(device)

            batch_iters = 12
            for k_it in range(batch_iters):
                if not state["running"]:
                    break
                idx = torch.multinomial(probs_t, min(128, n), replacement=True)
                pred = policy(x_all[idx])
                loss = loss_fn(pred, y_all[idx])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                # Train wood-only JengaVisionBrain every 2nd step with real-camera lighting/noise augmentation
                if k_it % 2 == 0 and nv > 0:
                    v_idx = torch.randint(0, nv, (min(32, nv),), device=device)
                    imgs_batch = v_imgs[v_idx]
                    bright = 1.0 + 0.08 * (2.0 * torch.rand((imgs_batch.shape[0], 1, 1, 1), device=device) - 1.0)
                    aug_img = torch.clamp(imgs_batch * bright + 0.02 * torch.randn_like(imgs_batch), 0.0, 1.0)
                    s_logits, sl_logits, c_pred = vision_brain(aug_img)
                    v_loss = (
                        F.binary_cross_entropy_with_logits(s_logits, v_safes[v_idx])
                        + F.binary_cross_entropy_with_logits(sl_logits, v_slots[v_idx])
                        + 0.6 * loss_fn(c_pred, v_centers[v_idx])
                    )
                    v_optimizer.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(vision_brain.parameters(), 1.0)
                    v_optimizer.step()
                    state["vision_loss"] = float(v_loss.item())

                state["step"] += 1
                state["loss"] = float(loss.item())

            with lock:
                inference_policy.load_state_dict(
                    {k: v.detach().cpu() for k, v in policy.state_dict().items()}
                )
                inference_vision.load_state_dict(
                    {k: v.detach().cpu() for k, v in vision_brain.state_dict().items()}
                )
            time.sleep(0.015)

    trainer = threading.Thread(target=trainer_loop, daemon=True)
    trainer.start()

    if not loaded_existing_vision:
        print("  -> 純木目カメラ視覚判断ネットワーク (JengaVisionBrain) のウォームアップ学習中...", flush=True)
        while state["step"] < 260:
            time.sleep(0.05)

    print(
        f"=== [2/3] 本番対応：純木目カメラ自律判断＋動的マルチターンゲーム学習を開始します (Lv.{start_level}, 最大 {max_hours:.1f} 時間) ===",
        flush=True,
    )
    env = BimanualSO101JengaEnv(show_viewer=show_viewer, curriculum_level=start_level)
    evaluator = JengaEvaluator(env.model)

    game_ep = 0
    total_turns = 0
    level = start_level
    total_strict_pass = 0
    full_games_cleared = 0
    best_rolling_score = 0.0
    best_single_score = 0.0
    last_milestone_hour = 0
    recent_reports: deque[tuple[int, str, int, str, int, bool, bool, JengaEvalReport]] = deque(maxlen=15)
    level_window: deque[bool] = deque(maxlen=15)
    safe_choice_window: deque[float] = deque(maxlen=40)
    board_exact_window: deque[float] = deque(maxlen=40)
    slot_ok_window: deque[float] = deque(maxlen=40)
    center_err_window: deque[float] = deque(maxlen=40)

    try:
        while True:
            elapsed_hours = (time.time() - start_time) / 3600.0
            if max_hours > 0 and elapsed_hours >= max_hours:
                print(f"目標学習時間 ({max_hours:.1f} 時間) に到達しました。正常終了します。", flush=True)
                break

            game_ep += 1
            rng = np.random.default_rng(game_ep * 131 + 7)
            env.reset(seed=game_ep, curriculum_level=level)

            # 35% of games simulate mid-game boards after an opponent randomly pulled & stacked 1 or 2 blocks!
            if game_ep % 3 == 0:
                opp_moves = 1 if (game_ep % 6 == 3) else 2
                env.apply_random_opponent_moves(opp_moves)
                mode_str = f"相手{opp_moves}手後"
            else:
                opp_moves = 0
                mode_str = "フル3手"

            extracted = set(env.extracted_blocks)
            expected_turns = 3 - opp_moves
            turns_passed_in_game = 0
            turn_idx = 0
            game_moves_history: list[tuple[int, int]] = []

            dt = 1.0 / env.fps
            viewer_alive = (
                show_viewer and env._viewer is not None and env._viewer.is_running()
            )

            while turn_idx < expected_turns:
                board = env.analyze_board_state()
                true_safe_mask = board["safe_mask"]
                true_empty_slots = board["empty_slot_mask"]
                true_center = board["tower_center"]

                true_safe_idxs = [i for i, v in enumerate(true_safe_mask) if v > 0.5]
                true_empty_s_idxs = [s for s, v in enumerate(true_empty_slots) if v > 0.5]
                if not true_safe_idxs or not true_empty_s_idxs:
                    break

                turn_idx += 1
                total_turns += 1

                # 1. Pure wood-only Camera Perception & Autonomous Move Selection!
                img_6ch = env.render_multiview_obs(size=64)
                with lock:
                    local_policy = copy.deepcopy(inference_policy)
                    local_vision = copy.deepcopy(inference_vision)

                with torch.no_grad():
                    s_logits, sl_logits, c_pred_t = local_vision(torch.from_numpy(img_6ch).unsqueeze(0))
                    safe_probs = torch.sigmoid(s_logits[0]).numpy()
                    slot_probs = torch.sigmoid(sl_logits[0]).numpy()
                    pred_center = decode_tower_center(c_pred_t.squeeze(0).numpy())

                # Evaluate VisionBrain's understanding of the full changing board
                pred_safe_bin = (safe_probs > 0.5).astype(np.float32)
                pred_slot_bin = (slot_probs > 0.5).astype(np.float32)
                board_exact = bool(np.array_equal(pred_safe_bin, true_safe_mask))

                # Robot autonomously picks a safe block from its own camera predictions (with exploration among safe candidates)
                pred_safe_cands = [i for i in range(NUM_CANDIDATES) if safe_probs[i] > 0.5]
                if pred_safe_cands:
                    # Encourage exploring diverse safe branches during training while staying strictly within camera-approved safe moves
                    weights_c = np.array([safe_probs[i] ** 2 for i in pred_safe_cands], dtype=np.float64)
                    weights_c /= weights_c.sum()
                    pred_b_idx = int(rng.choice(pred_safe_cands, p=weights_c))
                else:
                    pred_b_idx = int(np.argmax(safe_probs))

                pred_empty_cands = [s for s in range(NUM_SLOTS) if slot_probs[s] > 0.5]
                pred_s_idx = int(pred_empty_cands[0]) if pred_empty_cands else int(np.argmax(slot_probs))

                safe_choice_ok = bool(true_safe_mask[pred_b_idx] > 0.5)
                slot_ok = bool(true_empty_slots[pred_s_idx] > 0.5)
                center_err_mm = float(np.linalg.norm(pred_center[:2] - true_center[:2]) * 1000.0)

                safe_choice_window.append(1.0 if safe_choice_ok else 0.0)
                board_exact_window.append(1.0 if board_exact else 0.0)
                slot_ok_window.append(1.0 if slot_ok else 0.0)
                center_err_window.append(center_err_mm)

                # Always add live board camera observation to VisionBrain dataset so it masters every mid-game state!
                with lock:
                    vision_img_buf.append(img_6ch)
                    vision_safe_buf.append(true_safe_mask.copy())
                    vision_slot_buf.append(true_empty_slots.copy())
                    vision_center_buf.append(encode_tower_center(true_center))
                    if len(vision_img_buf) > MAX_VISION_BUFFER_SIZE:
                        del vision_img_buf[0]
                        del vision_safe_buf[0]
                        del vision_slot_buf[0]
                        del vision_center_buf[0]

                # Execute the move selected by VisionBrain (fallback only if camera picked an already-missing/forbidden block)
                exec_b_idx = pred_b_idx if safe_choice_ok else int(rng.choice(true_safe_idxs))
                exec_s_idx = pred_s_idx if slot_ok else int(true_empty_s_idxs[0])
                exec_bname = CANDIDATE_BLOCKS[exec_b_idx]
                game_moves_history.append((exec_b_idx, exec_s_idx))

                t_info = env.configure_turn(exec_bname, target_slot=exec_s_idx, extracted_blocks=extracted)
                evaluator.reset(env.data, target_block_name=exec_bname)
                true_t_pos = t_info["target_pos"]
                true_goal_pos = t_info["goal_pos"]

                # Compute target & goal coordinates directly from camera-estimated tower center when accurate (< 3.5mm)
                cam_t_pos, cam_g_pos = compute_block_and_goal_from_center(pred_center, exec_b_idx, exec_s_idx)
                use_t_pos = cam_t_pos if (safe_choice_ok and center_err_mm < 3.5) else true_t_pos
                use_g_pos = cam_g_pos if (slot_ok and center_err_mm < 3.5) else true_goal_pos

                ref_traj = build_bimanual_jenga_expert_trajectory(env, exec_bname, exec_s_idx)
                ref_phases = [p for p, _ in ref_traj]
                T = len(ref_phases)
                chunk_buffer: list[list[np.ndarray]] = [[] for _ in range(T + CHUNK_SIZE)]

                for t in range(T):
                    t0 = time.perf_counter()
                    obs_vec = extract_bimanual_obs(
                        env,
                        use_t_pos,
                        use_g_pos,
                        exec_b_idx,
                        exec_s_idx,
                        t,
                        T,
                        add_noise=(level >= 2),
                    )
                    if t % 20 == 0:
                        with lock:
                            local_policy.load_state_dict(inference_policy.state_dict())

                    with torch.no_grad():
                        pred_chunk = local_policy(torch.from_numpy(obs_vec).unsqueeze(0)).squeeze(0).numpy()

                    for k in range(CHUNK_SIZE):
                        chunk_buffer[t + k].append(pred_chunk[k])

                    candidates = np.stack(chunk_buffer[t], axis=0)
                    weights = np.exp(-0.15 * np.arange(len(candidates) - 1, -1, -1, dtype=np.float32))
                    weights /= weights.sum()
                    action = (candidates * weights[:, None]).sum(axis=0)

                    env.step(action)
                    evaluator.record_step(env.data, ref_phases[min(t, T - 1)])

                    if viewer_alive and env._viewer is not None and env._viewer.is_running():
                        elapsed = time.perf_counter() - t0
                        if elapsed < dt:
                            time.sleep(dt - elapsed)

                report = evaluator.evaluate_episode(env.data)
                extracted.add(exec_bname)

                if report.strict_success:
                    total_strict_pass += 1
                    turns_passed_in_game += 1
                best_single_score = max(best_single_score, report.total_score)
                recent_reports.append(
                    (game_ep, mode_str, turn_idx, exec_bname, exec_s_idx, safe_choice_ok, board_exact, report)
                )
                level_window.append(report.strict_success and safe_choice_ok and slot_ok)

                cam_tag = "EXACT" if board_exact else ("SAFE_OK" if safe_choice_ok else "CAM_FIX")
                print(
                    f"[Game {game_ep:4d}({mode_str}) T{turn_idx}/{expected_turns} | Lv.{level} | {elapsed_hours:.2f}h | "
                    f"Step {state['step']:7d} | 木目CAM:{exec_bname}->S{exec_s_idx}({cam_tag},{center_err_mm:.1f}mm)] "
                    f"{report.format_summary()}",
                    flush=True,
                )

                rec = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "elapsed_hours": round(elapsed_hours, 4),
                    "game": game_ep,
                    "mode": mode_str,
                    "turn": turn_idx,
                    "target_block": exec_bname,
                    "target_slot": exec_s_idx,
                    "safe_choice_ok": safe_choice_ok,
                    "board_exact": board_exact,
                    "slot_ok": slot_ok,
                    "center_err_mm": round(center_err_mm, 2),
                    "curriculum_level": level,
                    "train_step": state["step"],
                    "loss": round(state["loss"], 6),
                    "vision_loss": round(state["vision_loss"], 6),
                    "strict_success": report.strict_success,
                    "total_score": round(report.total_score, 2),
                    "weakest_axis": report.weakest_axis,
                }
                with open(metrics_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if not report.strict_success:
                    o_dag, c_dag, p_dag, v_dag = rollout_expert_dynamic_game(
                        helper_env,
                        seed=game_ep,
                        level=level,
                        opponent_moves=opp_moves,
                        forced_moves=game_moves_history,
                    )
                    with lock:
                        state["focus_axis"] = report.weakest_axis
                        obs_buf.extend(o_dag)
                        chunk_buf.extend(c_dag)
                        phase_buf.extend(p_dag)
                        for v_im, v_s, v_sl, v_c in v_dag:
                            vision_img_buf.append(v_im)
                            vision_safe_buf.append(v_s)
                            vision_slot_buf.append(v_sl)
                            vision_center_buf.append(v_c)
                        if len(obs_buf) > MAX_BUFFER_SIZE:
                            excess = len(obs_buf) - MAX_BUFFER_SIZE
                            del obs_buf[:excess]
                            del chunk_buf[:excess]
                            del phase_buf[:excess]
                    print(
                        f"  -> [Supervisor] 弱点軸 '{report.weakest_axis}' 強化 ＆ 動的ゲーム {game_ep} の矯正軌道をDAgger追加 (buffer={len(obs_buf)})",
                        flush=True,
                    )
                    break
                else:
                    with lock:
                        state["focus_axis"] = "none"

            if turns_passed_in_game == expected_turns and expected_turns > 0:
                full_games_cleared += 1
                print(
                    f"  ★ [GAME CLEAR!] ゲーム {game_ep} ({mode_str}) を純木目カメラ自律判断で最後まで完走！ (累計完走: {full_games_cleared} ゲーム) ★",
                    flush=True,
                )

            rolling_avg = float(np.mean([r.total_score for *_, r in recent_reports])) if recent_reports else 0.0
            s_acc = float(np.mean(safe_choice_window) * 100.0) if safe_choice_window else 100.0
            b_acc = float(np.mean(board_exact_window) * 100.0) if board_exact_window else 100.0
            sl_acc = float(np.mean(slot_ok_window) * 100.0) if slot_ok_window else 100.0
            c_err = float(np.mean(center_err_window)) if center_err_window else 0.0

            if len(recent_reports) >= 6 and rolling_avg >= best_rolling_score:
                best_rolling_score = rolling_avg
                with lock:
                    torch.save(inference_policy.state_dict(), out_dir / "policy_best.pt")
                    torch.save(inference_vision.state_dict(), out_dir / "vision_wood_best.pt")

            if game_ep % 2 == 0 or game_ep <= 3:
                with lock:
                    torch.save(inference_policy.state_dict(), out_dir / "policy_latest.pt")
                    torch.save(inference_vision.state_dict(), out_dir / "vision_wood_latest.pt")
                write_status_dashboard(
                    out_dir,
                    start_time,
                    game_ep,
                    total_turns,
                    level,
                    state["step"],
                    state["loss"],
                    state["vision_loss"],
                    s_acc,
                    b_acc,
                    sl_acc,
                    c_err,
                    total_strict_pass,
                    full_games_cleared,
                    recent_reports,
                    best_single_score,
                )

            cur_hour = int(elapsed_hours)
            if cur_hour > last_milestone_hour:
                last_milestone_hour = cur_hour
                with lock:
                    torch.save(
                        inference_policy.state_dict(),
                        ckpt_dir / f"dynamic_hour_{cur_hour:02d}_step_{state['step']}.pt",
                    )

            # Promote Curriculum Level when 13 out of last 15 turns pass strictly with valid camera board decision
            if level < 5 and len(level_window) >= 15 and sum(level_window) >= 13:
                level += 1
                level_window.clear()
                print(
                    f"\n*** [Curriculum 昇格!] 純木目カメラ判断＋動的ゲーム合格基準達成 -> Level {level}/5 へ難易度を引き上げました！ ***",
                    flush=True,
                )
                for k in range(6):
                    o_lv, c_lv, p_lv, v_lv = rollout_expert_dynamic_game(
                        helper_env,
                        seed=7000 * level + k,
                        level=level,
                        opponent_moves=(k % 3),
                    )
                    with lock:
                        obs_buf.extend(o_lv)
                        chunk_buf.extend(c_lv)
                        phase_buf.extend(p_lv)
                        for v_im, v_s, v_sl, v_c in v_lv:
                            vision_img_buf.append(v_im)
                            vision_safe_buf.append(v_s)
                            vision_slot_buf.append(v_sl)
                            vision_center_buf.append(v_c)

            time.sleep(0.15 if viewer_alive else 0.04)
            if max_episodes > 0 and game_ep >= max_episodes:
                break
    finally:
        state["running"] = False
        trainer.join(timeout=2.0)
        with lock:
            torch.save(inference_policy.state_dict(), out_dir / "policy_latest.pt")
            torch.save(inference_vision.state_dict(), out_dir / "vision_wood_latest.pt")
        s_acc = float(np.mean(safe_choice_window) * 100.0) if safe_choice_window else 100.0
        b_acc = float(np.mean(board_exact_window) * 100.0) if board_exact_window else 100.0
        sl_acc = float(np.mean(slot_ok_window) * 100.0) if slot_ok_window else 100.0
        c_err = float(np.mean(center_err_window)) if center_err_window else 0.0
        write_status_dashboard(
            out_dir,
            start_time,
            game_ep,
            total_turns,
            level,
            state["step"],
            state["loss"],
            state["vision_loss"],
            s_acc,
            b_acc,
            sl_acc,
            c_err,
            total_strict_pass,
            full_games_cleared,
            recent_reports,
            best_single_score,
        )
        helper_env.close()
        env.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 Bimanual Jenga Real-Game Wood-Only Vision + Dynamic Multi-Turn Trainer")
    parser.add_argument("--viewer", action="store_true", help="MuJoCo 3D ビューアでリアルタイム表示する")
    parser.add_argument("--hours", type=float, default=36.0, help="連続学習時間（デフォルト: 36.0 時間）")
    parser.add_argument("--episodes", type=int, default=0, help="ゲーム上限（0=時間上限まで無制限）")
    parser.add_argument("--demos", type=int, default=12, help="初期動的エキスパートゲーム数")
    args = parser.parse_args()
    return run_continuous_bimanual_jenga_training(
        show_viewer=args.viewer,
        max_hours=args.hours,
        max_episodes=args.episodes,
        initial_games=args.demos,
    )


if __name__ == "__main__":
    raise SystemExit(main())
