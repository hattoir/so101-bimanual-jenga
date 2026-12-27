"""双腕 SO-101 ジェンガ (Bimanual Jenga) 7軸物理評価システム (JengaEvaluator)。

の評価軸（100点満点）:
  ① 右腕プッシュ (PushPoke, /15点): 右アームがターゲットブロックを目標量(25〜38mm)押し出せたか
  ② タワー静止安定性 (TowerStability, /20点): 残り14本のブロックの変位が最小で、崩壊・落下がゼロか
  ③ 左腕両爪対向把持 (BilateralClamp, /15点): 左アームが突出部を固定爪・可動爪の両方で対向把持(>=1.5N)できたか
  ④ 水平軸方向引き抜き (AxialExtract, /15点): タワー外(y >= +9.5cm)へ水平に完全引き抜きできたか
  ⑤ 双腕協調安全性 (BimanualSafety, /10点): 左右アーム間衝突や他ブロックへの不要接触がないか
  ⑥ タワー上空リフト (TowerLift, /10点): 5段タワー頂上(z=10cm)を超える高さ(z >= 12.5cm)へ持ち上げたか
  ⑦ 最上段6段目積載 (TopStack, /15点): 5段タワーの上(z ≈ 10.7cm)へ水平に載せてリリースし静止したか
"""

from __future__ import annotations

from dataclasses import dataclass, field
import mujoco
import numpy as np


@dataclass
class JengaStepSnapshot:
    phase: str
    target_pos: np.ndarray
    max_other_disp: float
    fallen_blocks: int
    left_fix_force: float
    left_mov_force: float
    left_opposing_cos: float
    right_poke_force: float
    unwanted_arm_tower_contacts: int

    @property
    def is_left_bilateral_pinch(self) -> bool:
        return (
            self.left_fix_force >= 1.5
            and self.left_mov_force >= 1.5
            and self.left_opposing_cos >= 0.4
        )


@dataclass
class JengaEvalReport:
    push_poke_score: float = 0.0        # / 15.0
    tower_stability_score: float = 0.0  # / 20.0
    bilateral_clamp_score: float = 0.0  # / 15.0
    axial_extract_score: float = 0.0    # / 15.0
    bimanual_safety_score: float = 0.0  # / 10.0
    tower_lift_score: float = 0.0       # / 10.0
    top_stack_score: float = 0.0        # / 15.0
    total_score: float = 0.0            # / 100.0
    strict_success: bool = False
    weakest_axis: str = "none"
    diagnosis: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def format_summary(self) -> str:
        status = "JENGA_SUCCESS" if self.strict_success else f"FAIL(弱点:{self.weakest_axis})"
        return (
            f"[{status} | 総合 {self.total_score:5.1f}/100] "
            f"①右押出:{self.push_poke_score:4.1f}/15 "
            f"②塔安定:{self.tower_stability_score:4.1f}/20 "
            f"③左把持:{self.bilateral_clamp_score:4.1f}/15 "
            f"④引抜:{self.axial_extract_score:4.1f}/15 "
            f"⑤双腕安全:{self.bimanual_safety_score:4.1f}/10 "
            f"⑥リフト:{self.tower_lift_score:4.1f}/10 "
            f"⑦最上段積載:{self.top_stack_score:4.1f}/15 | "
            f"{self.diagnosis}"
        )


class JengaEvaluator:
    """双腕 SO-101 ジェンガの物理接触・タワー変位・6段目積載をフレーム単位で監視・採点する。"""

    def __init__(self, model: mujoco.MjModel, target_block_name: str = "jenga_2_1") -> None:
        self.model = model
        self.target_block_name = target_block_name
        self.target_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_block_name)
        self.other_bids: list[int] = []
        self.other_init_pos: np.ndarray = np.zeros((14, 3), dtype=np.float64)
        for l in range(5):
            for i in range(3):
                bname = f"jenga_{l}_{i}"
                if bname != target_block_name:
                    self.other_bids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname))

        self.l_grip_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_gripper")
        self.l_jaw_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_moving_jaw")
        self.r_grip_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_gripper")
        self.goal_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tower_top_goal")
        self.init_target_pos = np.array([0.24, 0.0, 0.060], dtype=np.float64)
        self.history: list[JengaStepSnapshot] = []

    def reset(self, data: mujoco.MjData, target_block_name: str = "jenga_2_1") -> None:
        if target_block_name != self.target_block_name:
            self.target_block_name = target_block_name
            self.target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, target_block_name)
            self.other_bids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"jenga_{l}_{i}")
                for l in range(5)
                for i in range(3)
                if f"jenga_{l}_{i}" != target_block_name
            ]
        self.init_target_pos = data.xpos[self.target_bid].copy()
        self.other_init_pos = np.array([data.xpos[bid].copy() for bid in self.other_bids])
        self.history.clear()

    def record_step(self, data: mujoco.MjData, phase: str) -> JengaStepSnapshot:
        t_pos = data.xpos[self.target_bid].copy()
        cur_others = np.array([data.xpos[bid] for bid in self.other_bids])
        disps = np.linalg.norm(cur_others - self.other_init_pos, axis=1)
        max_disp = float(np.max(disps)) if len(disps) > 0 else 0.0
        # A block is considered fallen if its Z height dropped by > 12mm from its initial layer Z
        fallen = int(np.sum((self.other_init_pos[:, 2] - cur_others[:, 2]) > 0.012))

        l_fix_f = 0.0
        l_mov_f = 0.0
        r_poke_f = 0.0
        n_fix: np.ndarray | None = None
        n_mov: np.ndarray | None = None
        unwanted_contacts = 0

        other_bid_set = set(self.other_bids)
        for i in range(data.ncon):
            c = data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            f6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, data, i, f6)
            fn = float(abs(f6[0]))

            if self.target_bid in (b1, b2):
                other_b = b2 if b1 == self.target_bid else b1
                sign = 1.0 if b1 == self.target_bid else -1.0
                normal = sign * c.frame[:3].copy()
                if other_b == self.l_grip_bid and fn > l_fix_f:
                    l_fix_f = fn
                    n_fix = normal
                elif other_b == self.l_jaw_bid and fn > l_mov_f:
                    l_mov_f = fn
                    n_mov = normal
                elif other_b == self.r_grip_bid and fn > r_poke_f:
                    r_poke_f = fn
            elif (b1 in other_bid_set or b2 in other_bid_set):
                arm_b = b2 if b1 in other_bid_set else b1
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, arm_b) or ""
                if bname.startswith(("left_", "right_")) and fn > 0.15:
                    unwanted_contacts += 1

        opp_cos = 0.0
        if n_fix is not None and n_mov is not None:
            opp_cos = float(max(0.0, -np.dot(n_fix, n_mov)))

        snap = JengaStepSnapshot(
            phase=phase,
            target_pos=t_pos,
            max_other_disp=max_disp,
            fallen_blocks=fallen,
            left_fix_force=l_fix_f,
            left_mov_force=l_mov_f,
            left_opposing_cos=opp_cos,
            right_poke_force=r_poke_f,
            unwanted_arm_tower_contacts=unwanted_contacts,
        )
        self.history.append(snap)
        return snap

    def evaluate_episode(self, data: mujoco.MjData) -> JengaEvalReport:
        if not self.history:
            return JengaEvalReport(weakest_axis="push_poke", diagnosis="履歴なし")

        poke_steps = [s for s in self.history if s.phase == "r_push"]
        clamp_steps = [s for s in self.history if s.phase in ("l_pinch", "hold_pinch")]
        pull_steps = [s for s in self.history if s.phase == "l_pull"]
        lift_steps = [s for s in self.history if s.phase in ("l_lift", "l_over")]
        hold_all = clamp_steps[-6:] + pull_steps + lift_steps
        final_snap = self.history[-1]

        # 1. Right Arm Push-Poke Score (/15): target block pushed out along +Y by 24..38mm
        if poke_steps:
            poke_dy = float(poke_steps[-1].target_pos[1] - self.init_target_pos[1])
        else:
            poke_dy = float(max(s.target_pos[1] - self.init_target_pos[1] for s in self.history))
        err_poke = max(0.0, abs(poke_dy - 0.032) - 0.006)
        push_poke_score = float(15.0 * np.clip(1.0 - err_poke / 0.025, 0.0, 1.0))

        # 2. Tower Stability Score (/20): max displacement of 14 non-target blocks & zero fallen blocks
        peak_other_disp = float(max(s.max_other_disp for s in self.history))
        end_other_disp = float(final_snap.max_other_disp)
        max_fallen = int(max(s.fallen_blocks for s in self.history))
        if max_fallen > 0:
            tower_stability_score = max(0.0, 5.0 - 2.0 * max_fallen)
        else:
            disp_factor = float(np.clip(1.0 - max(0.0, end_other_disp - 0.008) / 0.050, 0.0, 1.0))
            tower_stability_score = 20.0 * disp_factor

        # 3. Left Arm Bilateral Clamp Score (/15)
        if hold_all:
            bilat_ratio = float(np.mean([1.0 if s.is_left_bilateral_pinch else 0.0 for s in hold_all]))
            mean_force = float(np.mean([min(s.left_fix_force, s.left_mov_force) for s in hold_all]))
            bilateral_clamp_score = 15.0 * (0.7 * bilat_ratio + 0.3 * float(np.clip(mean_force / 4.0, 0.0, 1.0)))
        else:
            bilat_ratio = 0.0
            mean_force = 0.0
            bilateral_clamp_score = 0.0

        # 4. Axial Extraction Score (/15): pulled out by dy >= +0.090m without dropping
        if pull_steps:
            pull_end_y = float(pull_steps[-1].target_pos[1] - self.init_target_pos[1])
            pull_end_z = float(pull_steps[-1].target_pos[2])
        else:
            pull_end_y = float(max(s.target_pos[1] - self.init_target_pos[1] for s in self.history))
            pull_end_z = float(final_snap.target_pos[2])
        y_pull_ok = float(np.clip((pull_end_y - 0.035) / 0.055, 0.0, 1.0))
        z_pull_ok = 1.0 if pull_end_z >= (float(self.init_target_pos[2]) - 0.010) else 0.2
        axial_extract_score = 15.0 * y_pull_ok * z_pull_ok

        # 5. Bimanual Safety Score (/10)
        total_unwanted = sum(s.unwanted_arm_tower_contacts for s in self.history)
        bimanual_safety_score = float(10.0 * np.clip(1.0 - total_unwanted / 25.0, 0.0, 1.0))

        # 6. Tower Lift Score (/10): lifted above z = 0.125m
        max_z = float(max(s.target_pos[2] for s in self.history))
        tower_lift_score = float(10.0 * np.clip((max_z - 0.065) / 0.065, 0.0, 1.0))

        # 7. Top Stack & 90-Deg Orthogonal Orientation Score (/15):
        #    Layer 5 blocks run along Y, so Layer 6 MUST be rotated 90 deg to run along X (|long_axis_x| -> 1.0)!
        tower_top_xy = data.site_xpos[self.goal_site_id][:2]
        final_pos = final_snap.target_pos
        xy_err = float(np.linalg.norm(final_pos[:2] - tower_top_xy))
        z_on_top = 0.100 <= float(final_pos[2]) <= 0.118
        R_blk = data.xmat[self.target_bid].reshape(3, 3)
        long_axis = R_blk[:, 1]  # Local Y is the 72mm length axis of jenga_2_1
        ortho_cos = float(abs(long_axis[0]))  # 1.0 when aligned with World X (perpendicular to Layer 5)
        yaw_deg = float(np.degrees(np.arcsin(np.clip(ortho_cos, 0.0, 1.0))))
        if z_on_top and ortho_cos >= 0.85:
            pos_factor = float(np.clip(1.0 - max(0.0, xy_err - 0.015) / 0.030, 0.0, 1.0))
            ori_factor = float(np.clip((ortho_cos - 0.80) / 0.18, 0.0, 1.0))
            top_stack_score = 15.0 * (0.5 * pos_factor + 0.5 * ori_factor)
        else:
            top_stack_score = 0.0

        total = (
            push_poke_score
            + tower_stability_score
            + bilateral_clamp_score
            + axial_extract_score
            + bimanual_safety_score
            + tower_lift_score
            + top_stack_score
        )

        ratios = {
            "push_poke": push_poke_score / 15.0,
            "tower_stability": tower_stability_score / 20.0,
            "bilateral_clamp": bilateral_clamp_score / 15.0,
            "axial_extract": axial_extract_score / 15.0,
            "bimanual_safety": bimanual_safety_score / 10.0,
            "tower_lift": tower_lift_score / 10.0,
            "top_stack": top_stack_score / 15.0,
        }
        weakest = min(ratios, key=ratios.get)

        strict_success = bool(
            total >= 88.0
            and max_fallen == 0
            and push_poke_score >= 11.0
            and bilateral_clamp_score >= 11.0
            and axial_extract_score >= 11.0
            and top_stack_score >= 12.0
            and ortho_cos >= 0.92
        )

        if strict_success:
            diag = (
                f"完全成功! 押出={poke_dy*100:.1f}cm, 塔変位={end_other_disp*100:.2f}cm(落下0), "
                f"90°直交回転角={yaw_deg:.1f}°, 6段目中央誤差={xy_err*100:.1f}cm(z={final_pos[2]*100:.1f}cm)"
            )
        elif push_poke_score < 10.0:
            diag = f"右腕プッシュ量不足/過多 ({poke_dy*100:.1f}cm) -> r_pre/r_push を重点学習"
        elif bilateral_clamp_score < 10.0:
            diag = f"左腕の突出部把持失敗 (維持率={bilat_ratio*100:.0f}%) -> l_open/l_pinch を重点学習"
        elif axial_extract_score < 10.0:
            diag = f"水平引き抜き不足 (y={pull_end_y*100:.1f}cm) -> l_pull を重点学習"
        elif tower_lift_score < 7.0:
            diag = f"タワー上空へのリフト不足 (max_z={max_z*100:.1f}cm) -> l_lift/l_over を重点学習"
        elif top_stack_score < 12.0:
            diag = f"6段目直交積載ズレ (回転角={yaw_deg:.1f}°/目標90°, xy誤差={xy_err*100:.1f}cm, z={final_pos[2]*100:.1f}cm) -> l_over/l_stack/l_rel を重点学習"
        else:
            diag = f"タワー揺れ過大 (最大変位={end_other_disp*100:.1f}cm, 落下={max_fallen}本) -> 引き抜き・積載軌道を重点補正"

        return JengaEvalReport(
            push_poke_score=push_poke_score,
            tower_stability_score=tower_stability_score,
            bilateral_clamp_score=bilateral_clamp_score,
            axial_extract_score=axial_extract_score,
            bimanual_safety_score=bimanual_safety_score,
            tower_lift_score=tower_lift_score,
            top_stack_score=top_stack_score,
            total_score=total,
            strict_success=strict_success,
            weakest_axis=weakest,
            diagnosis=diag,
            metrics={
                "poke_dy_cm": poke_dy * 100.0,
                "end_other_disp_cm": end_other_disp * 100.0,
                "peak_other_disp_cm": peak_other_disp * 100.0,
                "fallen_blocks": float(max_fallen),
                "mean_clamp_force_N": mean_force,
                "pull_end_y_cm": pull_end_y * 100.0,
                "max_z_cm": max_z * 100.0,
                "ortho_yaw_deg": yaw_deg,
                "final_xy_err_cm": xy_err * 100.0,
                "final_z_cm": float(final_pos[2] * 100.0),
            },
        )
