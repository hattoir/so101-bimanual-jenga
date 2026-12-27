"""双腕 SO-101 (12-DoF) + 5段15本ジェンガタワー MuJoCo 物理環境 & カリキュラム生成モジュール。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

if (
    sys.platform.startswith("linux")
    and "MUJOCO_GL" not in os.environ
    and os.environ.get("SO101_SIM_VIEWER", "0") not in ("1", "true", "True")
    and "--viewer" not in sys.argv
):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
JENGA_SCENE_XML = ROOT / "sim" / "SO-ARM100" / "Simulation" / "SO101" / "scene_bimanual_jenga.xml"

ARM_JOINT_SUFFIXES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 6 candidate blocks across Layer 1 (z=0.028m) and Layer 3 (z=0.060m): Left, Center, Right
CANDIDATE_BLOCKS: tuple[str, ...] = (
    "jenga_0_0",
    "jenga_0_1",
    "jenga_0_2",
    "jenga_2_0",
    "jenga_2_1",
    "jenga_2_2",
)

SLOT_Y_OFFSETS: tuple[float, ...] = (-0.023, 0.002, 0.030)

# 5 physically validated 3-turn sequential Jenga games (covering all 6 blocks and all 3 Layer-6 slots!)
GAME_PATTERNS: tuple[tuple[tuple[str, int], ...], ...] = (
    (("jenga_0_1", 0), ("jenga_2_2", 1), ("jenga_2_0", 2)),
    (("jenga_0_0", 0), ("jenga_0_2", 1), ("jenga_2_1", 2)),
    (("jenga_0_2", 0), ("jenga_0_0", 1), ("jenga_2_1", 2)),
    (("jenga_2_2", 0), ("jenga_0_1", 1), ("jenga_2_0", 2)),
    (("jenga_2_1", 0), ("jenga_0_2", 1), ("jenga_0_0", 2)),
)


class BimanualSO101JengaEnv:
    """2台の SO-101 (Left: 引き抜き・最上段積載 / Right: 背面プッシュ・タワー安定化) によるジェンガ環境。"""

    def __init__(
        self,
        xml_path: str | Path | None = None,
        fps: int = 30,
        show_viewer: bool = False,
        curriculum_level: int = 1,
    ) -> None:
        self.xml_path = Path(xml_path) if xml_path else JENGA_SCENE_XML
        if not self.xml_path.exists():
            from scripts.build_jenga_scene import main as build_xml

            build_xml()
        self.fps = fps
        self.show_viewer = show_viewer
        self.curriculum_level = curriculum_level

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round((1.0 / self.fps) / self.model.opt.timestep)))

        self.left_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{s}")
            for s in ARM_JOINT_SUFFIXES
        ]
        self.right_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{s}")
            for s in ARM_JOINT_SUFFIXES
        ]
        self.left_qadrs = np.array([self.model.jnt_qposadr[j] for j in self.left_jids], dtype=np.int32)
        self.right_qadrs = np.array([self.model.jnt_qposadr[j] for j in self.right_jids], dtype=np.int32)
        self.left_dadrs = np.array([self.model.jnt_dofadr[j] for j in self.left_jids], dtype=np.int32)
        self.right_dadrs = np.array([self.model.jnt_dofadr[j] for j in self.right_jids], dtype=np.int32)
        self.arm_qadrs = np.concatenate([self.left_qadrs, self.right_qadrs])

        self.left_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_gripperframe")
        self.right_poke_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_poketip")
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tower_top_goal")

        self.target_block_name = "jenga_2_1"
        self.target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.target_block_name)
        self.target_slot = 1
        self.extracted_blocks: set[str] = set()

        self._base_qpos0 = self.model.qpos0.copy()
        self._base_geom_size = self.model.geom_size.copy()
        self._base_geom_rgba = self.model.geom_rgba.copy()
        self._base_geom_priority = self.model.geom_priority.copy()
        self._base_geom_friction = self.model.geom_friction.copy()
        self._base_geom_matid = self.model.geom_matid.copy()
        self._base_site_pos = self.model.site_pos.copy()
        self._base_body_mass = self.model.body_mass.copy()
        self._base_dof_damping = self.model.dof_damping.copy()
        self._base_dof_frictionloss = self.model.dof_frictionloss.copy()
        self._base_actuator_gainprm = self.model.actuator_gainprm.copy()
        self._base_actuator_biasprm = self.model.actuator_biasprm.copy()

        self._mat_target = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "jenga_target_mat")
        self._mat_light = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "jenga_wood_light")
        self._mat_warm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "jenga_wood_warm")

        self._viewer: Any = None
        self._renderer: mujoco.Renderer | None = None
        self._vision_renderer: mujoco.Renderer | None = None
        self.np_random = np.random.default_rng(0)
        self.obs_noise_std = 0.0
        self.encoder_quant_rad = 0.0

    def solve_arm_ik(
        self,
        prefix: str,
        site_name: str,
        target_pos: np.ndarray,
        wrist_roll_rad: float = 1.5708,
        gripper_rad: float = 0.0,
        wf_offset: float = 0.0,
    ) -> np.ndarray:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}{site_name}")
        jids = self.left_jids if prefix == "left_" else self.right_jids
        qadrs = self.left_qadrs if prefix == "left_" else self.right_qadrs
        dadrs = self.left_dadrs if prefix == "left_" else self.right_dadrs

        q_save = self.data.qpos.copy()
        for qa, val in zip(qadrs[:4], [0.0, 0.60, 0.85, -1.45]):
            self.data.qpos[qa] = val
        self.data.qpos[qadrs[4]] = wrist_roll_rad
        self.data.qpos[qadrs[5]] = gripper_rad

        for _ in range(150):
            # Enforce horizontal end-effector (sl + ef + wf = 0.0) so poker shaft stays strictly at z=0.060m
            self.data.qpos[qadrs[3]] = np.clip(
                -(self.data.qpos[qadrs[1]] + self.data.qpos[qadrs[2]]) + wf_offset,
                self.model.jnt_range[jids[3], 0],
                self.model.jnt_range[jids[3], 1],
            )
            mujoco.mj_forward(self.model, self.data)
            err = target_pos - self.data.site_xpos[site_id]
            if np.linalg.norm(err) < 2e-4:
                break
            jacp = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
            J = jacp[:, dadrs[:4]]
            J_eff = J[:, :3] + np.outer(J[:, 3], [0.0, -1.0, -1.0])
            dq = J_eff.T @ np.linalg.solve(J_eff @ J_eff.T + 1e-3 * np.eye(3), err)
            for i in range(3):
                self.data.qpos[qadrs[i]] = np.clip(
                    self.data.qpos[qadrs[i]] + 0.5 * dq[i],
                    self.model.jnt_range[jids[i], 0],
                    self.model.jnt_range[jids[i], 1],
                )
        self.data.qpos[qadrs[3]] = np.clip(
            -(self.data.qpos[qadrs[1]] + self.data.qpos[qadrs[2]]) + wf_offset,
            self.model.jnt_range[jids[3], 0],
            self.model.jnt_range[jids[3], 1],
        )
        res = np.array([self.data.qpos[qa] for qa in qadrs], dtype=np.float64)
        self.data.qpos[:] = q_save
        mujoco.mj_forward(self.model, self.data)
        return res

    def solve_topdown_left_ik(
        self,
        target_pos: np.ndarray,
        wrist_roll_rad: float = 1.5708,
        gripper_rad: float = 0.0,
    ) -> np.ndarray:
        """Left アームの手先を垂直下向き (sl + ef + wf = pi/2) に保ったまま target_pos へ到達する IK を解く。

        手先が垂直下向きのため、wrist_roll を 1.5708 (+90°) -> 0.0 (0°) に回すことで、
        把持したジェンガブロックを水平面内で正確に 90° (Y軸向き -> X軸向き) 回転できる。
        """
        site_id = self.left_site_id
        jids = self.left_jids
        qadrs = self.left_qadrs
        dadrs = self.left_dadrs

        q_save = self.data.qpos.copy()
        for qa, val in zip(qadrs[:4], [0.0, -0.5, 0.5, 1.5708]):
            self.data.qpos[qa] = val
        self.data.qpos[qadrs[4]] = wrist_roll_rad
        self.data.qpos[qadrs[5]] = gripper_rad

        for _ in range(150):
            self.data.qpos[qadrs[3]] = np.clip(
                1.570796 - (self.data.qpos[qadrs[1]] + self.data.qpos[qadrs[2]]),
                self.model.jnt_range[jids[3], 0],
                self.model.jnt_range[jids[3], 1],
            )
            mujoco.mj_forward(self.model, self.data)
            err = target_pos - self.data.site_xpos[site_id]
            if np.linalg.norm(err) < 3e-4:
                break
            jacp = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, None, site_id)
            J3 = np.column_stack(
                [
                    jacp[:, dadrs[0]],
                    jacp[:, dadrs[1]] - jacp[:, dadrs[3]],
                    jacp[:, dadrs[2]] - jacp[:, dadrs[3]],
                ]
            )
            dq3 = J3.T @ np.linalg.solve(J3 @ J3.T + 1e-3 * np.eye(3), err)
            for i in range(3):
                self.data.qpos[qadrs[i]] = np.clip(
                    self.data.qpos[qadrs[i]] + 0.5 * dq3[i],
                    self.model.jnt_range[jids[i], 0],
                    self.model.jnt_range[jids[i], 1],
                )
        self.data.qpos[qadrs[3]] = np.clip(
            1.570796 - (self.data.qpos[qadrs[1]] + self.data.qpos[qadrs[2]]),
            self.model.jnt_range[jids[3], 0],
            self.model.jnt_range[jids[3], 1],
        )
        res = np.array([self.data.qpos[qa] for qa in qadrs], dtype=np.float64)
        self.data.qpos[:] = q_save
        mujoco.mj_forward(self.model, self.data)
        return res

    def _ensure_viewer(self) -> None:
        if self.show_viewer and self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def reset(self, seed: int | None = None, curriculum_level: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        if curriculum_level is not None:
            self.curriculum_level = curriculum_level

        self.model.geom_size[:] = self._base_geom_size
        self.model.geom_rgba[:] = self._base_geom_rgba
        self.model.geom_priority[:] = self._base_geom_priority
        self.model.geom_friction[:] = self._base_geom_friction
        self.model.geom_matid[:] = self._base_geom_matid
        self.model.site_pos[:] = self._base_site_pos
        self.model.body_mass[:] = self._base_body_mass
        self.model.dof_damping[:] = self._base_dof_damping
        self.model.dof_frictionloss[:] = self._base_dof_frictionloss
        self.model.actuator_gainprm[:] = self._base_actuator_gainprm
        self.model.actuator_biasprm[:] = self._base_actuator_biasprm
        self.extracted_blocks.clear()

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._base_qpos0

        # Sim-to-Real Curriculum Domain Randomization (実機 SO-101 & 現実のジェンガ物理空間向け摂動)
        lvl = self.curriculum_level
        if lvl == 1:
            xy_jitter = 0.0025
            self.obs_noise_std = 0.0
            self.encoder_quant_rad = 0.0
        elif lvl == 2:
            xy_jitter = 0.0060
            self.obs_noise_std = 0.0005
            self.encoder_quant_rad = 2.0 * np.pi / 4096.0  # STS3215 12-bit magnetic encoder resolution
        elif lvl == 3:
            xy_jitter = 0.0090
            self.obs_noise_std = 0.0012
            self.encoder_quant_rad = 2.0 * np.pi / 4096.0
        elif lvl == 4:
            xy_jitter = 0.0110
            self.obs_noise_std = 0.0025
            self.encoder_quant_rad = 2.0 * np.pi / 4096.0
        else:
            xy_jitter = 0.0130
            self.obs_noise_std = 0.0035
            self.encoder_quant_rad = 2.0 * np.pi / 4096.0

        dx = float(self.np_random.uniform(-xy_jitter, xy_jitter))
        dy = float(self.np_random.uniform(-xy_jitter * 0.6, xy_jitter * 0.6))

        # Shift entire Jenga tower (15 blocks) by (dx, dy) + individual hand-stacking micro-jitter & mass/friction variation
        block_micro = 0.00010 * min(lvl - 1, 3)
        for l in range(5):
            for i in range(3):
                bname = f"jenga_{l}_{i}"
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_jnt")
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{bname}_geom")
                qadr = self.model.jnt_qposadr[jid]
                bx_jit = float(self.np_random.uniform(-block_micro, block_micro)) if (l != 2 or i != 1) else 0.0
                by_jit = float(self.np_random.uniform(-block_micro, block_micro)) if (l != 2 or i != 1) else 0.0
                self.data.qpos[qadr] += dx + bx_jit
                self.data.qpos[qadr + 1] += dy + by_jit
                if lvl >= 2:
                    # Real wood density variation (+/-12%) & wood-on-wood friction variation across ALL 15 blocks
                    self.model.body_mass[bid] = self._base_body_mass[bid] * float(self.np_random.uniform(0.88, 1.12))
                    if l == 2 and i == 1:
                        self.model.geom_friction[gid, 0] = float(self.np_random.uniform(0.11, 0.17))
                    else:
                        self.model.geom_friction[gid, 0] = float(self.np_random.uniform(0.24, 0.34))

        # Randomize STS3215 servo digital PD response, joint damping, and gear frictionloss for Sim-to-Real robustness
        if lvl >= 3:
            arm_dofs = np.concatenate([self.left_dadrs, self.right_dadrs])
            for d_idx in arm_dofs:
                self.model.dof_damping[d_idx] = self._base_dof_damping[d_idx] * float(self.np_random.uniform(0.92, 1.08))
                self.model.dof_frictionloss[d_idx] = self._base_dof_frictionloss[d_idx] * float(self.np_random.uniform(0.90, 1.10))
            for a_idx in range(self.model.nu):
                kp_scale = float(self.np_random.uniform(0.97, 1.03))
                kv_scale = float(self.np_random.uniform(0.94, 1.06))
                self.model.actuator_gainprm[a_idx, 0] = self._base_actuator_gainprm[a_idx, 0] * kp_scale
                self.model.actuator_biasprm[a_idx, 1] = self._base_actuator_biasprm[a_idx, 1] * kp_scale
                self.model.actuator_biasprm[a_idx, 2] = self._base_actuator_biasprm[a_idx, 2] * kv_scale

        # Initialize arms at collision-free IK home poses
        l_home = self.solve_topdown_left_ik(np.array([0.232 + dx, 0.090, 0.145]), 1.5708, 0.85)
        r_home = self.solve_arm_ik("right_", "poketip", np.array([0.240 + dx, -0.060, 0.060]), -1.5708, -0.15)
        self.data.qpos[self.left_qadrs] = l_home
        self.data.qpos[self.right_qadrs] = r_home
        self.data.ctrl[:6] = l_home
        self.data.ctrl[6:12] = r_home
        mujoco.mj_forward(self.model, self.data)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        self.configure_turn("jenga_2_1", target_slot=1)
        self._ensure_viewer()
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

        return {"dx": dx, "dy": dy, "target_pos": self.data.xpos[self.target_bid].copy()}

    def get_layer5_center(self) -> np.ndarray:
        l5_bids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"jenga_4_{i}")
            for i in range(3)
        ]
        return np.mean([self.data.xpos[b] for b in l5_bids], axis=0)

    def analyze_board_state(self) -> dict[str, Any]:
        """現在の物理ワールド上の全15本のジェンガ実座標からリアルタイムに盤面を解析する。

        Returns:
          - safe_mask: float32[6] (CANDIDATE_BLOCKS それぞれが今抜いても崩れない安全手なら 1.0、既抜/禁じ手なら 0.0)
          - empty_slot_mask: float32[3] (6段目 Slot 0:奥, 1:中央, 2:手前 それぞれが空いていれば 1.0)
          - tower_center: float64[3] (5段目3本から算出した現在のタワー中心 XY + Z)
          - present_blocks: set[str] (まだタワー内に残っているブロック名)
        """
        l5_center = self.get_layer5_center()
        cx, cy = float(l5_center[0]), float(l5_center[1])

        present_l0 = [False, False, False]
        present_l2 = [False, False, False]
        present_blocks: set[str] = set()
        layer6_ys: list[float] = []

        for l in range(5):
            for i in range(3):
                bn = f"jenga_{l}_{i}"
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bn)
                pos = self.data.xpos[bid]
                if pos[2] >= 0.098 and abs(pos[0] - cx) < 0.060 and abs(pos[1] - cy) < 0.060:
                    # Stacked on Layer 6
                    layer6_ys.append(float(pos[1] - cy))
                elif l == 0 and 0.020 <= pos[2] <= 0.040 and abs(pos[1] - cy) < 0.030:
                    present_l0[i] = True
                    present_blocks.add(bn)
                elif l == 2 and 0.050 <= pos[2] <= 0.072 and abs(pos[1] - cy) < 0.030:
                    present_l2[i] = True
                    present_blocks.add(bn)

        def layer_safe_flags(p: list[bool]) -> list[float]:
            # True Jenga physical support rules for a 3-block layer [Left, Center, Right]:
            # [1,1,1] -> any of L/C/R is safe; [0,1,1] -> only R is safe; [1,1,0] -> only L is safe;
            # [1,0,1] or [0,1,0] -> NONE is safe (removing any causes immediate tower collapse!)
            if p == [True, True, True]:
                return [1.0, 1.0, 1.0]
            if p == [False, True, True]:
                return [0.0, 0.0, 1.0]
            if p == [True, True, False]:
                return [1.0, 0.0, 0.0]
            return [0.0, 0.0, 0.0]

        safe_mask = np.array(
            layer_safe_flags(present_l0) + layer_safe_flags(present_l2),
            dtype=np.float32,
        )

        # Layer 6 slots: Slot 0 (Back ~ -0.023), Slot 1 (Center ~ +0.002), Slot 2 (Front ~ +0.030)
        empty_slot_mask = np.ones(3, dtype=np.float32)
        for dy in layer6_ys:
            slot_dists = [abs(dy - off) for off in SLOT_Y_OFFSETS]
            nearest_s = int(np.argmin(slot_dists))
            if slot_dists[nearest_s] < 0.016:
                empty_slot_mask[nearest_s] = 0.0

        return {
            "safe_mask": safe_mask,
            "empty_slot_mask": empty_slot_mask,
            "tower_center": np.array([cx, cy, 0.060], dtype=np.float64),
            "present_l0": present_l0,
            "present_l2": present_l2,
            "present_blocks": present_blocks,
        }

    def apply_random_opponent_moves(self, n_moves: int = 1) -> list[tuple[str, int]]:
        """本番の対戦・途中盤面を再現するため、相手プレイヤーがランダムに n_moves 本抜いて
        6段目の空きスロットへ90°直交積載した状態を物理エンジン上で生成する。
        """
        applied: list[tuple[str, int]] = []
        for _ in range(n_moves):
            board = self.analyze_board_state()
            safe_idxs = [i for i, v in enumerate(board["safe_mask"]) if v > 0.5]
            empty_slots = [s for s, v in enumerate(board["empty_slot_mask"]) if v > 0.5]
            if not safe_idxs or not empty_slots:
                break
            b_idx = int(self.np_random.choice(safe_idxs))
            bname = CANDIDATE_BLOCKS[b_idx]
            # Opponent places on the back-most or random empty slot on Layer 6
            s_idx = int(empty_slots[0])
            cx, cy = float(board["tower_center"][0]), float(board["tower_center"][1])
            slot_y = cy + SLOT_Y_OFFSETS[s_idx] + float(self.np_random.uniform(-0.002, 0.002))
            slot_x = cx + float(self.np_random.uniform(-0.003, 0.003))
            yaw_jit = float(self.np_random.uniform(-0.06, 0.06))
            ang = 0.5 * np.pi + yaw_jit

            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_jnt")
            qadr = self.model.jnt_qposadr[jid]
            self.data.qpos[qadr : qadr + 3] = [slot_x, slot_y, 0.1082]
            self.data.qpos[qadr + 3 : qadr + 7] = [np.cos(ang / 2.0), 0.0, 0.0, np.sin(ang / 2.0)]
            vadr = self.model.jnt_dofadr[jid]
            self.data.qvel[vadr : vadr + 6] = 0.0

            self.extracted_blocks.add(bname)
            applied.append((bname, s_idx))

        if applied:
            mujoco.mj_forward(self.model, self.data)
            for _ in range(30):
                mujoco.mj_step(self.model, self.data)
            if self._viewer is not None and self._viewer.is_running():
                self._viewer.sync()
        return applied

    def configure_turn(
        self,
        target_block_name: str,
        target_slot: int = 1,
        extracted_blocks: set[str] | None = None,
    ) -> dict[str, Any]:
        """マルチターンゲームの現在ターンで抜く対象ブロックと6段目積載スロット(0,1,2)を設定する。
        本番環境に合わせて全15本をリアルな木目色(色チート完全なし)に保ち、ガイド枠も非表示にする。
        """
        if extracted_blocks is not None:
            self.extracted_blocks = set(extracted_blocks)
        self.target_block_name = target_block_name
        self.target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_block_name)
        self.target_slot = int(target_slot)

        lvl = self.curriculum_level
        for l in range(5):
            for i in range(3):
                bn = f"jenga_{l}_{i}"
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{bn}_geom")
                # Zero color cheating: ALL 15 blocks stay natural wood colors!
                self.model.geom_matid[gid] = self._mat_light if (l + i) % 2 == 0 else self._mat_warm
                if bn == target_block_name:
                    self.model.geom_size[gid, 2] = 0.008 - 0.00008
                    slide_f = float(self.np_random.uniform(0.11, 0.16)) if lvl >= 2 else 0.14
                    self.model.geom_friction[gid] = [slide_f, 0.003, 0.0003]
                    self.model.geom_priority[gid] = 1
                elif bn in self.extracted_blocks:
                    self.model.geom_size[gid, 2] = 0.008
                    self.model.geom_friction[gid] = [0.28, 0.005, 0.0005]
                    self.model.geom_priority[gid] = 0
                else:
                    self.model.geom_size[gid, 2] = 0.008
                    other_f = float(self.np_random.uniform(0.24, 0.34)) if lvl >= 2 else 0.28
                    self.model.geom_friction[gid] = [other_f, 0.005, 0.0005]
                    self.model.geom_priority[gid] = 0

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        l5_center = self.get_layer5_center()
        slot_y = float(l5_center[1]) + SLOT_Y_OFFSETS[self.target_slot]
        self.model.site_pos[self.goal_site_id] = [float(l5_center[0]), slot_y, 0.108]
        self.model.site_rgba[self.goal_site_id, 3] = 0.0  # Keep invisible to cameras
        mujoco.mj_forward(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

        return {
            "target_block_name": self.target_block_name,
            "target_block_idx": CANDIDATE_BLOCKS.index(self.target_block_name),
            "target_slot": self.target_slot,
            "target_pos": self.data.xpos[self.target_bid].copy(),
            "goal_pos": self.data.site_xpos[self.goal_site_id].copy(),
        }

    def render_multiview_obs(self, size: int = 64) -> np.ndarray:
        """本番カメラ判断学習用: 色チート完全ゼロの tower_face (1/3段目の穴) + tower_top (6段目の空き枠)
        の2画面RGB画像を [6, size, size] (0..1 float32) で返す。
        """
        if self._vision_renderer is None:
            self._vision_renderer = mujoco.Renderer(self.model, height=size, width=size)
        self._vision_renderer.update_scene(self.data, camera="tower_face")
        img_face = self._vision_renderer.render().astype(np.float32) / 255.0
        self._vision_renderer.update_scene(self.data, camera="tower_top")
        img_top = self._vision_renderer.render().astype(np.float32) / 255.0
        both = np.concatenate([img_face, img_top], axis=-1)  # [H, W, 6]
        return np.transpose(both, (2, 0, 1)).copy()          # [6, H, W]

    def step(self, ctrl_12d: np.ndarray) -> None:
        self.data.ctrl[:12] = np.asarray(ctrl_12d, dtype=np.float64)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def render_camera(self, camera_name: str = "angle", width: int = 640, height: int = 480) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera_name)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self._vision_renderer is not None:
            try:
                self._vision_renderer.close()
            except Exception:
                pass
            self._vision_renderer = None


def build_bimanual_jenga_expert_trajectory(
    env: BimanualSO101JengaEnv,
    target_block_name: str | None = None,
    target_slot: int | None = None,
) -> list[tuple[str, np.ndarray]]:
    """指定された候補ブロック (jenga_0_0..2, jenga_2_0..2) と6段目スロット (0:奥, 1:中央, 2:手前) に合わせて
    90°向き変換付きの12-DoF双腕協調エキスパート軌道を生成する。
    """
    bname = target_block_name or env.target_block_name
    slot = env.target_slot if target_slot is None else int(target_slot)
    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bname)

    d = env.data
    init_t_pos = d.xpos[bid].copy()
    tx_b, ty_b, tz_b = float(init_t_pos[0]), float(init_t_pos[1]), float(init_t_pos[2])
    l5_center = env.get_layer5_center()
    tower_cx, tower_cy = float(l5_center[0]), float(l5_center[1])

    def solve_aligned_left_ik(pos: np.ndarray, wroll: float, grip: float) -> np.ndarray:
        q = env.solve_topdown_left_ik(pos, wroll, grip)
        if wroll > 0.5:
            q[4] = wroll + q[0] - 0.0487
        else:
            q[4] = 0.08
        return q

    cur_l = d.qpos[env.left_qadrs].copy()
    cur_r = d.qpos[env.right_qadrs].copy()

    z_grasp = tz_b + 0.0265
    push_extra = 0.008 if bname.startswith("jenga_0_") else 0.004
    grasp_y_off = 0.025 if bname.startswith("jenga_0_") else 0.023

    l_wait = solve_aligned_left_ik(np.array([tx_b, 0.095, 0.155]), 1.5708, 0.85)
    r_home = env.solve_arm_ik("right_", "poketip", np.array([tx_b, -0.060, tz_b + 0.0020]), -1.5708, -0.15)
    r_pre = env.solve_arm_ik("right_", "poketip", np.array([tx_b, ty_b - 0.046, tz_b + 0.0020]), -1.5708, -0.15)
    r_push = env.solve_arm_ik("right_", "poketip", np.array([tx_b, ty_b + push_extra, tz_b + 0.0020]), -1.5708, -0.15)

    poke_x = tx_b
    poke_y = ty_b + 0.035 + push_extra

    l_above = solve_aligned_left_ik(np.array([poke_x - 0.008, poke_y + grasp_y_off, 0.155]), 1.5708, 0.85)
    l_open = solve_aligned_left_ik(np.array([poke_x - 0.008, poke_y + grasp_y_off, z_grasp]), 1.5708, 0.85)
    l_pinch = solve_aligned_left_ik(np.array([poke_x + 0.005, poke_y + grasp_y_off, z_grasp]), 1.5708, -0.15)
    l_pull_mid = solve_aligned_left_ik(np.array([poke_x + 0.005, ty_b + 0.090, z_grasp - 0.0012]), 1.5708, -0.15)
    l_pull = solve_aligned_left_ik(np.array([poke_x + 0.005, ty_b + 0.124, z_grasp - 0.0012]), 1.5708, -0.15)
    l_lift = solve_aligned_left_ik(np.array([tx_b, ty_b + 0.120, 0.165]), 1.5708, -0.15)

    slot_y = tower_cy + SLOT_Y_OFFSETS[slot]
    l_over = solve_aligned_left_ik(np.array([tower_cx + 0.019, slot_y, 0.168]), 0.0, -0.15)
    # At z_stack = 0.1555m, actual jaw tips after 5mm gravity droop are at z = 0.1175m (> 0.1160m top of Layer 6 blocks!),
    # so the jaws release the block cleanly without ever touching adjacent blocks already on Layer 6!
    l_stack = solve_aligned_left_ik(np.array([tower_cx + 0.019, slot_y, 0.1555]), 0.0, -0.15)
    l_rel = l_stack.copy()
    l_rel[5] = 0.35
    l_ret = solve_aligned_left_ik(np.array([tower_cx + 0.019, slot_y, 0.170]), 0.0, 0.85)

    def interp12(
        la: np.ndarray,
        lb: np.ndarray,
        ra: np.ndarray,
        rb: np.ndarray,
        n: int,
        phase: str,
    ) -> list[tuple[str, np.ndarray]]:
        out: list[tuple[str, np.ndarray]] = []
        for t in np.linspace(0.0, 1.0, n, endpoint=True):
            l_cmd = (1.0 - t) * la + t * lb
            r_cmd = (1.0 - t) * ra + t * rb
            out.append((phase, np.concatenate([l_cmd, r_cmd]).astype(np.float32)))
        return out

    traj: list[tuple[str, np.ndarray]] = []
    traj.extend(interp12(cur_l, l_wait, cur_r, r_pre, 15, "r_pre"))
    traj.extend(interp12(l_wait, l_wait, r_pre, r_push, 28, "r_push"))
    traj.extend(interp12(l_wait, l_above, r_push, r_pre, 12, "l_open"))
    traj.extend(interp12(l_above, l_open, r_pre, r_home, 18, "l_open"))
    traj.extend(interp12(l_open, l_pinch, r_home, r_home, 18, "l_pinch"))
    traj.extend(interp12(l_pinch, l_pinch, r_home, r_home, 10, "hold_pinch"))
    traj.extend(interp12(l_pinch, l_pull_mid, r_home, r_home, 14, "l_pull"))
    traj.extend(interp12(l_pull_mid, l_pull, r_home, r_home, 14, "l_pull"))
    traj.extend(interp12(l_pull, l_lift, r_home, r_home, 22, "l_lift"))
    traj.extend(interp12(l_lift, l_over, r_home, r_home, 28, "l_over"))
    traj.extend(interp12(l_over, l_stack, r_home, r_home, 18, "l_stack"))
    traj.extend(interp12(l_stack, l_rel, r_home, r_home, 14, "l_rel"))
    traj.extend(interp12(l_rel, l_ret, r_home, r_home, 14, "l_ret"))
    return traj
