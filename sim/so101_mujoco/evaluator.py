"""SO-101 把持品質・マニピュレーション 6軸評価システム (GraspEvaluator)。

単なる「一瞬持ち上がったか」ではなく、物理接触（両爪の対向法線力）・ポケット深さ・リフト安定性・
水平搬送中の耐スリップ保持・ゴール配置精度の6軸（計100点満点）で各エピソードを厳格に採点・診断します。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import mujoco
import numpy as np


@dataclass
class StepContactSnapshot:
    phase: str
    cube_pos: np.ndarray
    grip_pos: np.ndarray
    goal_pos: np.ndarray
    fixed_jaw_force: float
    moving_jaw_force: float
    normal_alignment_cos: float  # 2つの爪の接触法線が対向しているか (理想: -1.0 付近 -> 正値化して 0..1)

    @property
    def is_bilateral_pinch(self) -> bool:
        return (
            self.fixed_jaw_force >= 1.5
            and self.moving_jaw_force >= 1.5
            and self.normal_alignment_cos >= 0.5
        )


@dataclass
class GraspEvalReport:
    align_score: float = 0.0          # / 15.0: アプローチ・降下時の位置整列度
    bilateral_score: float = 0.0      # / 25.0: 両爪対向ピンチ把持力・接触維持率
    pocket_depth_score: float = 0.0   # / 15.0: 爪ポケット奥への挿入深さ
    lift_hold_score: float = 0.0      # / 15.0: リフト到達高さと保持安定性
    transport_hold_score: float = 0.0 # / 15.0: 水平旋回搬送中の非落下・保持率
    goal_place_score: float = 0.0     # / 15.0: 緑ゴールパッドへの最終配置精度
    total_score: float = 0.0          # / 100.0
    strict_success: bool = False
    weakest_axis: str = "none"
    diagnosis: str = ""
    metrics: dict[str, float] = field(default_factory=dict)

    def format_summary(self) -> str:
        status = "STRICT_SUCCESS" if self.strict_success else f"FAIL (課題軸: {self.weakest_axis})"
        return (
            f"[{status} | 総合 {self.total_score:5.1f}/100点] "
            f"①整列:{self.align_score:4.1f}/15 "
            f"②両爪対向力:{self.bilateral_score:4.1f}/25 "
            f"③深さ:{self.pocket_depth_score:4.1f}/15 "
            f"④リフト:{self.lift_hold_score:4.1f}/15 "
            f"⑤搬送保持:{self.transport_hold_score:4.1f}/15 "
            f"⑥ゴール配置:{self.goal_place_score:4.1f}/15 | "
            f"診断: {self.diagnosis}"
        )


class GraspEvaluator:
    """MuJoCo の接触力・幾何関係から6軸の把持評価スコアを算出する監視クラス。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube_red")
        self.grip_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.jaw_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        self.grip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.goal_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.history: list[StepContactSnapshot] = []

    def reset(self) -> None:
        self.history.clear()

    def record_step(self, data: mujoco.MjData, phase: str) -> StepContactSnapshot:
        cube_pos = data.xpos[self.cube_body_id].copy()
        grip_pos = data.site_xpos[self.grip_site_id].copy()
        goal_pos = data.site_xpos[self.goal_site_id].copy()

        f_fix = 0.0
        f_mov = 0.0
        n_fix: np.ndarray | None = None
        n_mov: np.ndarray | None = None

        for i in range(data.ncon):
            c = data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if self.cube_body_id not in (b1, b2):
                continue
            other_b = b2 if b1 == self.cube_body_id else b1
            sign = 1.0 if b1 == self.cube_body_id else -1.0
            f6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.model, data, i, f6)
            fn = float(abs(f6[0]))  # normal force magnitude
            normal_on_cube = sign * c.frame[:3].copy()

            if other_b == self.grip_body_id and fn > f_fix:
                f_fix = fn
                n_fix = normal_on_cube
            elif other_b == self.jaw_body_id and fn > f_mov:
                f_mov = fn
                n_mov = normal_on_cube

        opposing_cos = 0.0
        if n_fix is not None and n_mov is not None:
            # Opposing normals have dot(n_fix, n_mov) ~ -1.0 -> -dot in [0, 1]
            opposing_cos = float(max(0.0, -np.dot(n_fix, n_mov)))

        snap = StepContactSnapshot(
            phase=phase,
            cube_pos=cube_pos,
            grip_pos=grip_pos,
            goal_pos=goal_pos,
            fixed_jaw_force=f_fix,
            moving_jaw_force=f_mov,
            normal_alignment_cos=opposing_cos,
        )
        self.history.append(snap)
        return snap

    def evaluate_episode(self) -> GraspEvalReport:
        if not self.history:
            return GraspEvalReport(weakest_axis="all", diagnosis="ステップ履歴なし")

        desc_steps = [s for s in self.history if s.phase == "descend"]
        grasp_steps = [s for s in self.history if s.phase == "grasp"]
        lift_steps = [s for s in self.history if s.phase == "lift"]
        trans_steps = [s for s in self.history if s.phase == "transport"]
        hold_steps = grasp_steps[-6:] + lift_steps + trans_steps
        final_step = self.history[-1]

        # 1. Align Score (/15): distance between gripperframe and cube at end of descend
        if desc_steps:
            align_err = float(np.linalg.norm(desc_steps[-1].grip_pos - desc_steps[-1].cube_pos))
        else:
            align_err = float(min(np.linalg.norm(s.grip_pos - s.cube_pos) for s in self.history))
        align_score = float(15.0 * np.clip(1.0 - (align_err - 0.010) / 0.035, 0.0, 1.0))

        # 2. Bilateral Force-Closure Score (/25): ratio of bilateral pinch + force magnitude during hold
        if hold_steps:
            bilateral_ratio = float(np.mean([1.0 if s.is_bilateral_pinch else 0.0 for s in hold_steps]))
            mean_min_force = float(
                np.mean([min(s.fixed_jaw_force, s.moving_jaw_force) for s in hold_steps])
            )
            force_factor = float(np.clip(mean_min_force / 4.0, 0.0, 1.0))
            bilateral_score = 25.0 * (0.7 * bilateral_ratio + 0.3 * force_factor)
        else:
            bilateral_ratio = 0.0
            mean_min_force = 0.0
            bilateral_score = 0.0

        # 3. Pocket Depth Score (/15): distance between cube and gripperframe when pinched
        pinch_steps = [s for s in hold_steps if s.is_bilateral_pinch]
        if pinch_steps:
            mean_pocket_dist = float(np.mean([np.linalg.norm(s.cube_pos - s.grip_pos) for s in pinch_steps]))
            pocket_depth_score = float(15.0 * np.clip(1.0 - (mean_pocket_dist - 0.008) / 0.025, 0.0, 1.0))
        else:
            mean_pocket_dist = 0.10
            pocket_depth_score = 0.0

        # 4. Lift Hold Score (/15): cube height at end of lift phase
        if lift_steps:
            lift_end_z = float(lift_steps[-1].cube_pos[2])
            max_lift_z = float(max(s.cube_pos[2] for s in lift_steps))
            lift_hold_score = float(15.0 * np.clip((lift_end_z - 0.015) / 0.055, 0.0, 1.0))
        else:
            max_lift_z = float(max(s.cube_pos[2] for s in self.history))
            lift_end_z = max_lift_z
            lift_hold_score = float(15.0 * np.clip((max_lift_z - 0.015) / 0.055, 0.0, 1.0))

        # 5. Transport Hold Score (/15): cube stays elevated and pinched through end of transport
        if trans_steps:
            trans_end_z = float(trans_steps[-1].cube_pos[2])
            trans_min_z = float(min(s.cube_pos[2] for s in trans_steps))
            trans_bilateral = float(np.mean([1.0 if s.is_bilateral_pinch else 0.0 for s in trans_steps]))
            z_factor = float(np.clip((trans_end_z - 0.015) / 0.045, 0.0, 1.0))
            transport_hold_score = 15.0 * (0.6 * z_factor + 0.4 * trans_bilateral)
        else:
            trans_end_z = 0.015
            trans_min_z = 0.015
            transport_hold_score = 0.0

        # 6. Goal Placement Score (/15): final XY distance to green goal pad & resting on table
        final_dist_xy = float(np.linalg.norm(final_step.cube_pos[:2] - final_step.goal_pos[:2]))
        final_z = float(final_step.cube_pos[2])
        xy_score = float(np.clip(1.0 - max(0.0, final_dist_xy - 0.015) / 0.060, 0.0, 1.0))
        resting_bonus = 1.0 if final_z <= 0.025 else 0.5
        goal_place_score = 15.0 * xy_score * resting_bonus

        total = (
            align_score
            + bilateral_score
            + pocket_depth_score
            + lift_hold_score
            + transport_hold_score
            + goal_place_score
        )

        axis_ratios = {
            "align": align_score / 15.0,
            "bilateral": bilateral_score / 25.0,
            "pocket_depth": pocket_depth_score / 15.0,
            "lift": lift_hold_score / 15.0,
            "transport": transport_hold_score / 15.0,
            "goal_place": goal_place_score / 15.0,
        }
        weakest_axis = min(axis_ratios, key=axis_ratios.get)

        strict_success = bool(
            total >= 85.0
            and bilateral_score >= 18.0
            and transport_hold_score >= 11.0
            and goal_place_score >= 11.0
            and final_dist_xy <= 0.035
        )

        if strict_success:
            diagnosis = f"両爪対向把持(平均{mean_min_force:.1f}N)・空中搬送(高さ{trans_end_z*100:.1f}cm)・ゴール配置(誤差{final_dist_xy*100:.1f}cm)すべて合格"
        elif align_score < 9.0:
            diagnosis = f"降下時の手先アプローチ位置ズレ ({align_err*100:.1f}cm) -> approach/descend 軌道を重点学習"
        elif bilateral_score < 15.0:
            diagnosis = f"両爪の対向ピンチ力不足 (維持率{bilateral_ratio*100:.0f}%, 平均力{mean_min_force:.1f}N) -> grasp 閉鎖フェーズを重点学習"
        elif lift_hold_score < 10.0:
            diagnosis = f"リフト高さ不足 ({lift_end_z*100:.1f}cm) -> lift フェーズを重点学習"
        elif transport_hold_score < 11.0:
            diagnosis = f"水平搬送中にスリップ落下 (搬送末期高さ{trans_end_z*100:.1f}cm) -> transport フェーズを重点学習"
        else:
            diagnosis = f"ゴール配置誤差 ({final_dist_xy*100:.1f}cm > 3.5cm) -> place/release フェーズを重点学習"

        return GraspEvalReport(
            align_score=align_score,
            bilateral_score=bilateral_score,
            pocket_depth_score=pocket_depth_score,
            lift_hold_score=lift_hold_score,
            transport_hold_score=transport_hold_score,
            goal_place_score=goal_place_score,
            total_score=total,
            strict_success=strict_success,
            weakest_axis=weakest_axis,
            diagnosis=diagnosis,
            metrics={
                "align_err_cm": align_err * 100.0,
                "bilateral_ratio": bilateral_ratio,
                "mean_pinch_force_N": mean_min_force,
                "lift_end_z_cm": lift_end_z * 100.0,
                "trans_end_z_cm": trans_end_z * 100.0,
                "final_dist_goal_cm": final_dist_xy * 100.0,
            },
        )
