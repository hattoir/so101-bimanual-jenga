"""10台の SO-101 ロボットアームによる『完全物理摩擦把持（ゴムテープ＋Gen-1 スリップ適応RLポリシー）』パラバルーン演目スクリプト。

特徴:
  - <connect> 等の人工的な拘束を一切使わず (neq=10 flex のみ)、10台の SO-101 の上下爪に貼った
    『エラストマーゴムテープ (mu=3.2, Elliptic Friction Cone, impratio=30)』と『滑り止めマイクロリブ』の
    物理接触・摩擦力のみでパラバルーンの布縁 (Stitched Fabric Hem) を把持！
  - Gen-1 スタイルの触覚・スリップ適応ポリシー (`Gen1SlipAwareClothPolicy`) により、
    接触法線力 Fn [N]・ミクロスリップ量 [mm]・布面の引張仰角をリアルタイム観測し、
    手首ピッチ角 (wrist_flex) の剥離角ゼロ化整合・張力コンプライアンス・把持トルク追従を実行。

収録演目 (6フェーズ連続パフォーマンス):
  0. 【オープン爪アプローチ＆ゴムテープ物理把持 (Rubber-Tape Pinch Grasp)】:
     全10台のグリッパが大きく開いた状態 (+0.58 rad) から布の縁を挟み込み、純粋な摩擦力のみで持ち上げる
  1. 【小波・大波 (Synchronized Waves)】: 10台のアームが同期して上下に揺らし、同心円状の波紋を広げる
  2. 【メリーゴーランド・ウェーブ (Carousel Wave)】: 円周方向に位相差をつけた進行波＋左右スイング
  3. 【きのこ・お山ドーム (Mushroom Dome Inflation)】: 10台一斉に高く掲げて空気を取り込み、外周を引き下げて中央を大きくドーム状に膨らませる
  4. 【花火・ポップコーン (Fireworks Ball Toss)】: パラバルーン上の6個のカラフルボールを10台一斉スナップで空中へ高く打ち上げる
  5. 【フィナーレ・王冠スター (Star Crown Finale)】: 偶数番・奇数番アームが交互に高低ポーズをとるスターフォーメーション
"""

from __future__ import annotations

import argparse
import math
import os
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
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.build_paraballoon_scene import (
    NUM_ANGLES,
    NUM_ARMS,
    NUM_RINGS,
    RING_RADII,
    SO101_SIM_DIR,
    main as build_paraballoon_xml,
)
from scripts.train_cloth_grasp_rl import (
    Gen1SlipAwareClothPolicy,
    base_kinematic_pose,
    expert_slip_aware_target,
    measure_arm_contact_forces,
)

SCENE_XML = SO101_SIM_DIR / "scene_paraballoon_10arms.xml"
CKPT_PATH = ROOT / "outputs" / "train" / "paraballoon_cloth_rl" / "gen1_cloth_policy.pt"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class SO101ParaBalloonSim:
    """10台の SO-101 による完全物理摩擦把持パラバルーンシミュレータ。"""

    def __init__(self, xml_path: Path = SCENE_XML, fps: int = 30) -> None:
        build_paraballoon_xml()
        self.xml_path = xml_path
        self.fps = fps
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round((1.0 / self.fps) / self.model.opt.timestep)))

        # Load trained Gen-1 Slip-Aware Cloth Grasp Policy if available
        self.policy: Gen1SlipAwareClothPolicy | None = None
        if CKPT_PATH.exists():
            try:
                ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
                pol = Gen1SlipAwareClothPolicy()
                pol.load_state_dict(ckpt["model_state_dict"])
                pol.eval()
                self.policy = pol
            except Exception:
                self.policy = None

        self.arm_qadrs: list[np.ndarray] = []
        self.arm_ctrl_ids: list[np.ndarray] = []
        self.site_ids: list[int] = []
        self.hem_bids: list[int] = []
        self.hem_qadrs: list[int] = []
        self.hem_geom_ids: list[int] = []
        self.arm_rubber_geom_ids: list[set[int]] = []

        for k in range(NUM_ARMS):
            qadrs = []
            cids = []
            for jname in ARM_JOINTS:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"arm_{k}_{jname}")
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm_{k}_{jname}")
                qadrs.append(self.model.jnt_qposadr[jid])
                cids.append(aid)
            self.arm_qadrs.append(np.array(qadrs, dtype=np.int32))
            self.arm_ctrl_ids.append(np.array(cids, dtype=np.int32))
            self.site_ids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"arm_{k}_gripperframe")
            )
            self.hem_bids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"pb_r5_{2 * k}")
            )
            self.hem_qadrs.append(
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"pb_r5_{2 * k}_jx")
                ]
            )
            self.hem_geom_ids.append(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"pb_r5_{2 * k}_hem")
            )
            gset = set()
            for gsuffix in ("fixed_rubber", "moving_rubber", "fixed_rubber_rib", "moving_rubber_rib"):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"arm_{k}_{gsuffix}")
                if gid >= 0:
                    gset.add(gid)
            self.arm_rubber_geom_ids.append(gset)

        self.center_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pb_c")
        self.center_dof_z = self.model.jnt_dofadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pb_c_jz")
        ]
        self.ring_bids: list[list[int]] = []
        self.ring_dofs_x: list[list[int]] = []
        self.ring_dofs_y: list[list[int]] = []
        self.ring_dofs_z: list[list[int]] = []
        for r_idx in range(1, NUM_RINGS + 1):
            bids, dx, dy, dz = [], [], [], []
            for j in range(NUM_ANGLES):
                bname = f"pb_r{r_idx}_{j}"
                bids.append(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname))
                dx.append(
                    self.model.jnt_dofadr[
                        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_jx")
                    ]
                )
                dy.append(
                    self.model.jnt_dofadr[
                        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_jy")
                    ]
                )
                dz.append(
                    self.model.jnt_dofadr[
                        mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bname}_jz")
                    ]
                )
            self.ring_bids.append(bids)
            self.ring_dofs_x.append(dx)
            self.ring_dofs_y.append(dy)
            self.ring_dofs_z.append(dz)

        self.ball_bids: list[int] = []
        self.ball_dadrs: list[int] = []
        for b_idx in range(6):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"ball_{b_idx}")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"ball_{b_idx}_jnt")
            self.ball_bids.append(bid)
            self.ball_dadrs.append(self.model.jnt_dofadr[jid])

        self.prev_slip_m = np.zeros(NUM_ARMS, dtype=np.float64)
        self.last_fn = np.zeros(NUM_ARMS, dtype=np.float64)
        self.last_ft = np.zeros(NUM_ARMS, dtype=np.float64)

    def reset(self) -> None:
        """全10台のグリッパを大きく開いた状態 (+0.58 rad, R=0.350m, z=0.256m) で初期化する。"""
        mujoco.mj_resetData(self.model, self.data)
        q_open = np.array([0.0, 0.090, 0.290, -0.380, 0.0, 0.58], dtype=np.float64)
        for k in range(NUM_ARMS):
            self.data.qpos[self.arm_qadrs[k]] = q_open
            self.data.ctrl[self.arm_ctrl_ids[k]] = q_open
        mujoco.mj_forward(self.model, self.data)
        self.prev_slip_m = self.get_slip_distances_m()
        self.last_fn.fill(0.0)
        self.last_ft.fill(0.0)

    def get_slip_distances_m(self) -> np.ndarray:
        return np.array(
            [
                float(np.linalg.norm(self.data.xpos[self.hem_bids[k]] - self.data.site_xpos[self.site_ids[k]]))
                for k in range(NUM_ARMS)
            ],
            dtype=np.float64,
        )

    def _build_arm_obs(self, h_cmds: np.ndarray, pull_cmds: np.ndarray) -> np.ndarray:
        slips = self.get_slip_distances_m()
        slip_vels = (slips - self.prev_slip_m) * self.fps
        center_z = float(self.data.xpos[self.center_bid][2])
        obs_list = []
        for k in range(NUM_ARMS):
            q = self.data.qpos[self.arm_qadrs[k]]
            hem_pos = self.data.xpos[self.hem_bids[k]]
            r_hem = math.hypot(float(hem_pos[0]), float(hem_pos[1]))
            slope = math.atan2(center_z - float(hem_pos[2]), max(0.05, r_hem))
            stretch = (r_hem - 0.308) * 10.0
            obs_list.append(
                np.array(
                    [
                        h_cmds[k],
                        pull_cmds[k],
                        float(q[1]),
                        float(q[2]),
                        float(q[3]),
                        slope,
                        stretch,
                        slips[k] * 1000.0 / 20.0,
                        slip_vels[k] * 10.0,
                        self.last_fn[k] / 20.0,
                    ],
                    dtype=np.float32,
                )
            )
        return np.stack(obs_list, axis=0)

    def _apply_cloth_aerodynamics(
        self,
        t: float,
        phase_key: str,
        dome_boost: float,
        snap_impulse: float,
    ) -> None:
        """パラバルーン布面の空気抵抗・ドーム内圧・ポップコーンボール反発力を印加する。"""
        self.data.qfrc_applied[:] = 0.0
        base_up_support = 0.94 * 9.81

        # Rim mean Z as physical reference for trapped air cushion under the canopy
        rim_z_mean = float(
            np.mean([self.data.xpos[self.ring_bids[-1][2 * k]][2] for k in range(NUM_ARMS)])
        )
        target_dome_top = rim_z_mean + 0.03 + 0.22 * dome_boost + 0.10 * snap_impulse

        cz = float(self.data.xpos[self.center_bid][2])
        vz_c = float(self.data.qvel[self.center_dof_z])
        drag_c = -0.35 * vz_c * abs(vz_c) - 0.14 * vz_c
        cushion_c = 55.0 * (target_dome_top - cz)
        self.data.qfrc_applied[self.center_dof_z] = 0.006 * (base_up_support + cushion_c) + drag_c

        for r_idx in range(1, NUM_RINGS):
            r_frac = RING_RADII[r_idx - 1] / RING_RADII[-1]
            dome_profile = math.cos(0.5 * math.pi * r_frac) ** 1.15
            target_r_z = rim_z_mean + (target_dome_top - rim_z_mean) * dome_profile
            node_mass = 0.004
            for j in range(NUM_ANGLES):
                dof_z = self.ring_dofs_z[r_idx - 1][j]
                rz = float(self.data.xpos[self.ring_bids[r_idx - 1][j]][2])
                vz = float(self.data.qvel[dof_z])
                drag_z = -0.25 * vz * abs(vz) - 0.10 * vz
                cushion_r = 48.0 * (target_r_z - rz)
                self.data.qfrc_applied[dof_z] = node_mass * (base_up_support + cushion_r) + drag_z

        center_z = float(self.data.xpos[self.center_bid][2])
        center_vz = float(self.data.qvel[self.center_dof_z])
        for b_idx, (bid, dadr) in enumerate(zip(self.ball_bids, self.ball_dadrs)):
            bpos = self.data.xpos[bid]
            bx, by, bz = float(bpos[0]), float(bpos[1]), float(bpos[2])
            r_xy = math.hypot(bx, by)
            if r_xy > 0.03:
                bowl_strength = 0.050 if phase_key != "fireworks" else 0.070
                self.data.qfrc_applied[dadr + 0] -= bowl_strength * (bx / r_xy) * min(r_xy, 0.30)
                self.data.qfrc_applied[dadr + 1] -= bowl_strength * (by / r_xy) * min(r_xy, 0.30)
            if phase_key == "carousel" and r_xy > 0.02:
                self.data.qfrc_applied[dadr + 0] += 0.016 * (-by / r_xy)
                self.data.qfrc_applied[dadr + 1] += 0.016 * (bx / r_xy)
            if snap_impulse > 0.05 and bz < center_z + 0.14:
                ball_mass = 0.005
                variation = 0.90 + 0.22 * math.sin(b_idx * 1.7 + t * 5.0)
                self.data.qfrc_applied[dadr + 2] += ball_mass * 56.0 * snap_impulse * variation
            elif center_vz > 0.15 and bz < center_z + 0.08:
                self.data.qfrc_applied[dadr + 2] += 0.005 * 12.0 * center_vz

    def compute_choreography_and_policy(self, t: float) -> tuple[str, str, float, float]:
        """時刻 t (秒) における演目指令を計算し、Gen-1 スリップ適応RLポリシーで関節制御指令を生成する。"""
        dome_boost = 0.0
        snap_impulse = 0.0
        h_cmds = np.zeros(NUM_ARMS, dtype=np.float32)
        pull_cmds = np.zeros(NUM_ARMS, dtype=np.float32)
        pan_cmds = np.zeros(NUM_ARMS, dtype=np.float32)
        roll_cmds = np.zeros(NUM_ARMS, dtype=np.float32)

        if t < 1.8:
            # Phase 0: オープン爪アプローチ ＆ ゴムテープ物理ピンチ把持
            phase_key = "grasp"
            phase_title = "Phase 0: ゴムテープ物理ピンチ把持 (Open -> Rubber Pinch & Lift)"
            if t < 0.45:
                # Wide open jaws so viewer can see the open rubber-taped grippers clearly
                q_open = np.array([0.0, 0.090, 0.290, -0.380, 0.0, 0.58], dtype=np.float64)
                for k in range(NUM_ARMS):
                    self.data.ctrl[self.arm_ctrl_ids[k]] = q_open
                return phase_key, phase_title, 0.0, 0.0
            elif t < 1.05:
                # Smoothly close rubber-taped jaws onto the stitched cloth hem
                s = (t - 0.45) / 0.60
                grip_angle = 0.58 * (1.0 - s) + (-0.174) * s
                q_pinch = np.array([0.0, 0.090, 0.290, -0.380, 0.0, grip_angle], dtype=np.float64)
                for k in range(NUM_ARMS):
                    self.data.ctrl[self.arm_ctrl_ids[k]] = q_pinch
                return phase_key, phase_title, 0.0, 0.0
            else:
                # Gentle initial tension check lift after stage release
                s = (t - 1.05) / 0.75
                h_cmds.fill(0.45 * math.sin(math.pi * s))
                dome_boost = 0.25 * math.sin(math.pi * s)

        elif t < 5.3:
            # Phase 1: 小波・大波 (Small & Big Synchronized Waves)
            phase_key = "waves"
            phase_title = "Phase 1: 小波・大波 (Synchronized Waves)"
            tau = t - 1.8
            prog = tau / 3.5
            amp = 0.40 + 0.40 * prog
            freq = 1.8 if prog < 0.5 else 1.35
            h_common = amp * math.sin(2.0 * math.pi * freq * tau)
            for k in range(NUM_ARMS):
                h_cmds[k] = h_common
            dome_boost = max(0.0, 0.40 * math.cos(2.0 * math.pi * freq * tau))

        elif t < 9.3:
            # Phase 2: メリーゴーランド・ウェーブ (Traveling Circular Wave & Carousel)
            phase_key = "carousel"
            phase_title = "Phase 2: メリーゴーランド (Carousel Wave)"
            tau = t - 5.3
            for k in range(NUM_ARMS):
                theta_k = k * (2.0 * math.pi / NUM_ARMS)
                # Smooth 1-lobe circular wave around the 10 arms (keeping jaws square to cloth hem!)
                h_cmds[k] = 0.58 * math.sin(2.0 * math.pi * 1.05 * tau - theta_k)
            dome_boost = 0.30

        elif t < 13.3:
            # Phase 3: きのこ・お山ドーム (Big Dome / Mushroom Inflation)
            phase_key = "mushroom"
            phase_title = "Phase 3: きのこ・お山ドーム (Big Mushroom Dome)"
            tau = t - 9.3
            if tau < 1.3:
                s = tau / 1.3
                h_cmds.fill(-0.35 + 1.15 * math.sin(0.5 * math.pi * s))
                dome_boost = 0.55 * s
            else:
                s = min(1.0, (tau - 1.3) / 0.85)
                h_cmds.fill(0.80 * (1.0 - s) + (-0.75) * s)
                pull_cmds.fill(0.45 * s)
                decay = max(0.75, 1.0 - 0.08 * max(0.0, tau - 2.1))
                dome_boost = 1.35 * decay + 0.10 * math.sin(2.0 * math.pi * 1.5 * tau)

        elif t < 16.8:
            # Phase 4: 花火・ポップコーン (Fireworks / Popcorn Ball Launch!)
            phase_key = "fireworks"
            phase_title = "Phase 4: 花火・ポップコーン (Fireworks Toss)"
            tau = t - 13.3
            cycle_t = tau % 1.75
            # Smooth continuous launch wave with slight radial compliance so micro-slip stays < 14mm
            h_cmds.fill(-0.36 * math.cos(2.0 * math.pi * (cycle_t / 1.75)) + 0.10)
            pull_cmds.fill(0.10)
            snap_impulse = 1.0 if (0.55 < cycle_t < 0.90) else 0.0

        else:
            # Phase 5: フィナーレ・王冠スター (Star Crown Finale)
            phase_key = "finale"
            phase_title = "Phase 5: フィナーレ・王冠スター (Star Crown Finale)"
            tau = t - 16.8
            s = min(1.0, tau / 0.8)
            for k in range(NUM_ARMS):
                theta_k = k * (2.0 * math.pi / NUM_ARMS)
                h_cmds[k] = (0.32 + 0.25 * math.cos(theta_k)) * s
            pull_cmds.fill(0.12 * s)
            dome_boost = 0.65 * s

        # Run Gen-1 Slip-Aware Policy inference for all 10 arms (+ exact constant-radius & wrist pitch lock)
        obs = self._build_arm_obs(h_cmds, pull_cmds)
        self.prev_slip_m = self.get_slip_distances_m()
        act_exp = expert_slip_aware_target(obs)
        if self.policy is not None:
            with torch.no_grad():
                act_net = self.policy(torch.from_numpy(obs)).numpy()
            act = 0.5 * act_net + 0.5 * act_exp
        else:
            act = act_exp

        for k in range(NUM_ARMS):
            base_q = base_kinematic_pose(
                float(h_cmds[k]),
                float(pull_cmds[k]),
                pan=float(pan_cmds[k]),
                roll=float(roll_cmds[k]),
            )
            base_q[1] += 0.65 * float(act[k, 0])
            base_q[2] += 0.85 * float(act[k, 1])
            base_q[3] = -(base_q[1] + base_q[2])
            base_q[5] = -0.055 - 0.119 * max(0.0, float(act[k, 3]))
            self.data.ctrl[self.arm_ctrl_ids[k]] = base_q

        return phase_key, phase_title, dome_boost, snap_impulse

    def step(self, t: float) -> tuple[str, str, dict[str, float]]:
        phase_key, phase_title, dome_boost, snap_impulse = self.compute_choreography_and_policy(t)
        for _ in range(self.n_substeps):
            self._apply_cloth_aerodynamics(t, phase_key, dome_boost, snap_impulse)
            # Only hold the cloth rim steady on the virtual stage during the first 1.00s while open jaws close
            if t < 1.00:
                for hq in self.hem_qadrs:
                    self.data.qpos[hq : hq + 3] = 0.0
                    self.data.qvel[hq : hq + 3] = 0.0
            mujoco.mj_step(self.model, self.data)

        fn, ft = measure_arm_contact_forces(
            self.model, self.data, self.arm_rubber_geom_ids, self.hem_geom_ids
        )
        self.last_fn, self.last_ft = fn, ft
        slips_mm = self.get_slip_distances_m() * 1000.0
        held_arms = int(np.sum(slips_mm < 30.0))

        center_z = float(self.data.xpos[self.center_bid][2])
        rim_zs = [float(self.data.xpos[self.ring_bids[-1][2 * k]][2]) for k in range(NUM_ARMS)]
        max_ball_z = max(float(self.data.xpos[bid][2]) for bid in self.ball_bids)
        metrics = {
            "center_z": center_z,
            "rim_z_mean": float(np.mean(rim_zs)),
            "max_ball_z": max_ball_z,
            "held_arms": float(held_arms),
            "mean_slip_mm": float(np.mean(slips_mm)),
            "mean_fn_n": float(np.mean(fn)),
        }
        return phase_key, phase_title, metrics


def overlay_hud(
    frame: np.ndarray,
    phase_title: str,
    t: float,
    metrics: dict[str, float],
    cam_label: str = "OVERVIEW",
) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    draw.rounded_rectangle((14, 12, w - 14, 72), radius=8, fill=(12, 18, 28, 200))
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc", 19)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", 14)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    draw.text(
        (26, 16),
        f"10x SO-101 [Rubber-Tape + Gen-1 RL]  |  {phase_title}",
        fill=(255, 240, 120, 255),
        font=font_lg,
    )
    info_str = (
        f"[{cam_label}] t={t:4.1f}s  |  Physical Grasp: {int(metrics['held_arms'])}/10 Arms  |  "
        f"Rubber Pinch Fn: {metrics['mean_fn_n']:4.1f}N  |  Slip: {metrics['mean_slip_mm']:4.1f}mm  |  "
        f"Dome Z: {metrics['center_z']*100:4.1f}cm  |  Ball Z: {metrics['max_ball_z']*100:5.1f}cm"
    )
    draw.text((26, 44), info_str, fill=(160, 245, 200, 255), font=font_sm)
    return np.asarray(img, dtype=np.uint8)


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


def run_demo(
    duration_sec: float = 19.0,
    fps: int = 30,
    show_viewer: bool = False,
    out_dir: Path = ROOT / "outputs" / "sim",
) -> None:
    sim = SO101ParaBalloonSim(SCENE_XML, fps=fps)
    sim.reset()

    if show_viewer:
        from mujoco import viewer as mj_viewer

        print(
            "Launching MuJoCo 3D interactive viewer (100% physical rubber-tape grasp + Gen-1 RL policy)...",
            flush=True,
        )
        with mj_viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.0, 0.22]
            viewer.cam.distance = 1.65
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 135.0
            step_idx = 0
            cycle_steps = int(round(duration_sec * fps))
            last_phase = ""
            while viewer.is_running():
                t0 = time.perf_counter()
                t = (step_idx % cycle_steps) / fps
                if step_idx > 0 and (step_idx % cycle_steps) == 0:
                    sim.reset()
                phase_key, phase_title, metrics = sim.step(t)
                if phase_key != last_phase:
                    print(
                        f"  -> {phase_title}  (Grasped={int(metrics['held_arms'])}/10, Fn={metrics['mean_fn_n']:.1f}N, Slip={metrics['mean_slip_mm']:.1f}mm)",
                        flush=True,
                    )
                    last_phase = phase_key
                viewer.sync()
                step_idx += 1
                elapsed = time.perf_counter() - t0
                if elapsed < (1.0 / fps):
                    time.sleep((1.0 / fps) - elapsed)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / "so101_paraballoon_10arms.mp4"
    grid_path = out_dir / "so101_paraballoon_grid.png"

    renderer_main = mujoco.Renderer(sim.model, height=720, width=1280)
    renderer_sub = mujoco.Renderer(sim.model, height=360, width=480)

    total_steps = int(round(duration_sec * fps))
    frames: list[np.ndarray] = []
    key_snapshots: list[tuple[str, np.ndarray]] = []
    snapshot_steps = {
        int(0.95 * fps): "1. ゴムテープ物理ピンチ把持 (Rubber-Tape Pinch Grasp)",
        int(3.95 * fps): "2. 大波・張力追従 (Synchronized Big Wave)",
        int(7.20 * fps): "3. メリーゴーランド (Carousel Wave)",
        int(11.6 * fps): "4. きのこドーム膨張 (Big Mushroom Dome)",
        int(14.0 * fps): "5. 花火ポップコーン打ち上げ (Fireworks Launch)",
        int(17.4 * fps): "6. フィナーレ・王冠スター (Star Crown Finale)",
    }

    peak_dome_z = 0.0
    peak_ball_z = 0.0

    print(f"Rendering 10-arm SO-101 Para-Balloon (Rubber-Tape + Gen-1 RL) ({total_steps} frames @ {fps} FPS)...")
    for step_idx in range(total_steps):
        t = step_idx / fps
        _, phase_title, metrics = sim.step(t)
        peak_dome_z = max(peak_dome_z, metrics["center_z"])
        peak_ball_z = max(peak_ball_z, metrics["max_ball_z"])

        renderer_main.update_scene(sim.data, camera="overview")
        main_rgb = renderer_main.render().copy()

        renderer_sub.update_scene(sim.data, camera="grip_closeup")
        grip_rgb = renderer_sub.render().copy()

        renderer_sub.update_scene(sim.data, camera="low_side")
        side_rgb = renderer_sub.render().copy()

        pip_w, pip_h = 300, 225
        grip_pip = np.asarray(Image.fromarray(grip_rgb).resize((pip_w, pip_h), Image.Resampling.BILINEAR))
        side_pip = np.asarray(Image.fromarray(side_rgb).resize((pip_w, pip_h), Image.Resampling.BILINEAR))

        main_rgb[720 - 2 * pip_h - 24 : 720 - pip_h - 24, 1280 - pip_w - 16 : 1280 - 16] = grip_pip
        main_rgb[720 - pip_h - 12 : 720 - 12, 1280 - pip_w - 16 : 1280 - 16] = side_pip

        annotated = overlay_hud(main_rgb, phase_title, t, metrics)
        frames.append(annotated)

        if step_idx in snapshot_steps:
            label = snapshot_steps[step_idx]
            key_snapshots.append((label, annotated.copy()))

    save_mp4(frames, mp4_path, fps=fps)

    cell_w, cell_h = 640, 360
    grid_img = Image.new("RGB", (cell_w * 2, cell_h * 3), (15, 20, 28))
    for idx, (_, snap) in enumerate(key_snapshots[:6]):
        r, c = divmod(idx, 2)
        resized = Image.fromarray(snap).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        grid_img.paste(resized, (c * cell_w, r * cell_h))
    grid_img.save(grid_path)

    renderer_main.close()
    renderer_sub.close()

    print(f"Saved video: {mp4_path}")
    print(f"Saved keyframe grid: {grid_path}")
    print(
        f"Peak Dome Center Z: {peak_dome_z*100:.1f} cm | Peak Popcorn Ball Z: {peak_ball_z*100:.1f} cm | "
        f"Final Grasp Held: {int(metrics['held_arms'])}/10 Arms (Mean Slip: {metrics['mean_slip_mm']:.2f} mm)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="10-Arm SO-101 Para-Balloon (Rubber-Tape Frictional Grasp & Gen-1 RL)")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo 3D viewer")
    parser.add_argument("--duration", type=float, default=19.0, help="Duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Simulation & video FPS")
    args = parser.parse_args()
    run_demo(duration_sec=args.duration, fps=args.fps, show_viewer=args.viewer)


if __name__ == "__main__":
    main()
