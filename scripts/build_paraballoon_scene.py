"""10台の SO-101 ロボットアームによる『完全物理摩擦把持（ゴムテープ仕様）』パラバルーン MuJoCo シーン生成スクリプト。

特徴:
  - <connect> 等の人工的な拘束（チート）を一切廃止し、100% 物理接触と摩擦力のみで布を把持！
  - 全10台の SO-101 の固定爪 (fixed_jaw) と可動爪 (moving_jaw) の内側に、肉厚エラストマー『ゴムテープ (Rubber Grip Tape)』
    および滑り止めマイクロリブ (Anti-Slip Micro-Ribs) を装着 (`cone="elliptic"`, `impratio="30"`, `mu=3.2`)
  - 10色のレインボー・パラバルーン (`<deformable><flex>`) の外周10箇所に、布の折り返し縁（Stitched Fabric Hem Capsule）を配置
  - パラバルーンの上で跳ねる軽量カラフルボール (ポップコーン/花火演出用 6個) を配置
"""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SO101_SIM_DIR = ROOT / "sim" / "SO-ARM100" / "Simulation" / "SO101"

NUM_ARMS = 10
NUM_ANGLES = 20  # 10 sectors * 2 subdivisions per sector
NUM_RINGS = 5
BASE_RADIUS = 0.720
BASE_Z = 0.080

# Exact neutral jaw pinch radius & height for SO-101 at (lift=+0.090, elbow=+0.290, wrist_flex=-0.380)
INITIAL_RIM_RADIUS = 0.350
INITIAL_RIM_Z = 0.256
RING_RADII = (0.070, 0.140, 0.210, 0.280, INITIAL_RIM_RADIUS)

# 10 vivid Rainbow Para-Balloon sector colors
SECTOR_COLORS: tuple[tuple[str, str], ...] = (
    ("red", "0.96 0.20 0.22 1.0"),
    ("orange", "0.98 0.52 0.12 1.0"),
    ("yellow", "0.98 0.86 0.14 1.0"),
    ("lime", "0.56 0.88 0.18 1.0"),
    ("green", "0.15 0.78 0.36 1.0"),
    ("teal", "0.12 0.82 0.76 1.0"),
    ("sky", "0.18 0.62 0.96 1.0"),
    ("blue", "0.26 0.36 0.96 1.0"),
    ("purple", "0.62 0.26 0.94 1.0"),
    ("magenta", "0.94 0.24 0.68 1.0"),
)


def make_arm_body_xml(
    arm_idx: int,
    pos: str,
    quat: str,
    rgba_main: str,
    use_rubber_tape: bool = True,
) -> str:
    """指定インデックス (arm_0 .. arm_9) で SO-101 アームの body ツリーを生成する。
    use_rubber_tape=True のとき、上下の爪の内側に高摩擦エラストマーゴムテープと滑り止めリブを装着する。
    """
    prefix = f"arm_{arm_idx}_"
    pad_thick = 0.0058 if use_rubber_tape else 0.0038
    mu_str = "3.2 0.10 0.01" if use_rubber_tape else "0.18 0.005 0.0005"
    rubber_rgba = "0.10 0.11 0.13 1.0" if use_rubber_tape else "0.75 0.75 0.78 0.6"

    if use_rubber_tape:
        fixed_rib_xml = (
            f'\n                <geom name="{prefix}fixed_rubber_rib" type="capsule" '
            f'fromto="-0.0044 -0.015 -0.088 -0.0044 0.015 -0.088" size="0.0025" '
            f'rgba="0.06 0.06 0.08 1.0" friction="{mu_str}" condim="4" priority="2" '
            f'solref="0.005 1.0" solimp="0.92 0.99 0.001" contype="2" conaffinity="2"/>'
            f'\n                <geom name="{prefix}fixed_rubber_back_rib" type="capsule" '
            f'fromto="-0.0044 -0.015 -0.061 -0.0044 0.015 -0.061" size="0.0025" '
            f'rgba="0.06 0.06 0.08 1.0" friction="{mu_str}" condim="4" priority="2" '
            f'solref="0.005 1.0" solimp="0.92 0.99 0.001" contype="2" conaffinity="2"/>'
            f'\n                <geom name="{prefix}fixed_rubber_cheek_l" type="box" '
            f'pos="-0.0020 -0.0165 -0.0750" size="0.0055 0.0020 0.0180" '
            f'rgba="0.08 0.09 0.11 1.0" friction="{mu_str}" condim="4" priority="2" contype="2" conaffinity="2"/>'
            f'\n                <geom name="{prefix}fixed_rubber_cheek_r" type="box" '
            f'pos="-0.0020 0.0165 -0.0750" size="0.0055 0.0020 0.0180" '
            f'rgba="0.08 0.09 0.11 1.0" friction="{mu_str}" condim="4" priority="2" contype="2" conaffinity="2"/>'
            f'\n                <geom name="{prefix}fixed_rubber_stripe" type="box" '
            f'pos="-0.0110 0.0 -0.0750" size="0.0046 0.0155 0.0210" '
            f'rgba="0.95 0.55 0.10 0.95" contype="0" conaffinity="0" group="2"/>'
        )
        moving_rib_xml = (
            f'\n                  <geom name="{prefix}moving_rubber_rib" type="capsule" '
            f'fromto="-0.0130 -0.065 0.0038 -0.0130 -0.065 0.0338" size="0.0025" '
            f'rgba="0.06 0.06 0.08 1.0" friction="{mu_str}" condim="4" priority="2" '
            f'solref="0.005 1.0" solimp="0.92 0.99 0.001" contype="2" conaffinity="2"/>'
            f'\n                  <geom name="{prefix}moving_rubber_stripe" type="box" '
            f'pos="-0.0080 -0.0525 0.0188" size="0.0046 0.0210 0.0155" '
            f'rgba="0.95 0.55 0.10 0.95" contype="0" conaffinity="0" group="2"/>'
        )
    else:
        fixed_rib_xml = ""
        moving_rib_xml = ""

    return f"""
    <!-- ==================== {prefix.upper()} SO-101 ARM ==================== -->
    <body name="{prefix}base" pos="{pos}" quat="{quat}" childclass="so101_arm">
      <inertial pos="0.0137179 -5.19711e-05 0.0334843" mass="0.147" fullinertia="0.000114686 0.000136117 0.000130364 -4.59787e-07 4.97151e-06 9.75275e-08"/>
      <geom type="mesh" class="visual" pos="-0.00636471 -9.94414e-05 -0.0024" quat="0.5 0.5 0.5 0.5" mesh="base_motor_holder_so101_v1" rgba="{rgba_main}"/>
      <geom type="mesh" class="visual" pos="-0.00636471 -8.97657e-09 -0.0024" quat="0.5 0.5 0.5 0.5" mesh="base_so101_v2" rgba="{rgba_main}"/>
      <geom type="mesh" class="visual" pos="0.0263353 -8.97657e-09 0.0437" quat="1 0 0 0" mesh="sts3215_03a_v1" material="servo_black"/>
      <geom type="mesh" class="visual" pos="-0.0309827 -0.000199441 0.0474" quat="0.5 0.5 0.5 0.5" mesh="waveshare_mounting_plate_so101_v2" rgba="{rgba_main}"/>
      <site group="3" name="{prefix}baseframe" pos="0 0 0" quat="1 0 0 0"/>

      <body name="{prefix}shoulder" pos="0.0388353 -8.97657e-09 0.0624" quat="3.56167e-16 1.22818e-15 -1 -4.14635e-16">
        <joint axis="0 0 1" name="{prefix}shoulder_pan" type="hinge" range="-1.91986218 1.91986218" class="sts3215"/>
        <inertial pos="-0.0307604 -1.66727e-05 -0.0252713" mass="0.100006" fullinertia="8.3759e-05 8.10403e-05 2.39783e-05 7.55525e-08 -1.16342e-06 1.54663e-07"/>
        <geom type="mesh" class="visual" pos="-0.0303992 0.000422241 -0.0417" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_v1" material="servo_black"/>
        <geom type="mesh" class="visual" pos="-0.0675992 -0.000177759 0.0158499" quat="0.5 0.5 -0.5 0.5" mesh="motor_holder_so101_base_v1" rgba="{rgba_main}"/>
        <geom type="mesh" class="visual" pos="0.0122008 2.22413e-05 0.0464" quat="0.707107 -0.707107 0 0" mesh="rotation_pitch_so101_v1" rgba="{rgba_main}"/>

        <body name="{prefix}upper_arm" pos="-0.0303992 -0.0182778 -0.0542" quat="0.5 -0.5 -0.5 -0.5">
          <joint axis="0 0 1" name="{prefix}shoulder_lift" type="hinge" range="-1.74532925 1.74532925" class="sts3215"/>
          <inertial pos="-0.0898471 -0.00838224 0.0184089" mass="0.103" fullinertia="4.08002e-05 0.000147318 0.000142487 -1.97819e-05 -4.03016e-08 8.97326e-09"/>
          <geom type="mesh" class="visual" pos="-0.11257 -0.0155 0.0187" quat="0 -0.707107 0.707107 0" mesh="sts3215_03a_v1" material="servo_black"/>
          <geom type="mesh" class="visual" pos="-0.065085 0.012 0.0182" quat="0 1 0 0" mesh="upper_arm_so101_v1" rgba="{rgba_main}"/>

          <body name="{prefix}lower_arm" pos="-0.11257 -0.028 0" quat="0.707107 0 0 0.707107">
            <joint axis="0 0 1" name="{prefix}elbow_flex" type="hinge" range="-1.69 1.69" class="sts3215"/>
            <inertial pos="-0.0980701 0.00324376 0.0182831" mass="0.104" fullinertia="2.87438e-05 0.000159844 0.00014529 7.41152e-06 1.26409e-06 -4.90188e-08"/>
            <geom type="mesh" class="visual" pos="-0.0648499 -0.032 0.0182" quat="0 1 0 0" mesh="under_arm_so101_v1" rgba="{rgba_main}"/>
            <geom type="mesh" class="visual" pos="-0.0648499 -0.032 0.018" quat="0 -1 0 0" mesh="motor_holder_so101_wrist_v1" rgba="{rgba_main}"/>
            <geom type="mesh" class="visual" pos="-0.1224 0.0052 0.0187" quat="0 0 1 0" mesh="sts3215_03a_v1" material="servo_black"/>

            <body name="{prefix}wrist" pos="-0.1349 0.0052 0" quat="0.707107 0 0 -0.707107">
              <joint axis="0 0 1" name="{prefix}wrist_flex" type="hinge" range="-1.65806285 1.65806273" class="sts3215"/>
              <inertial pos="-0.000103312 -0.0386143 0.0281156" mass="0.079" fullinertia="3.68263e-05 2.5391e-05 2.1e-05 1.7893e-08 -5.28128e-08 3.6412e-06"/>
              <geom type="mesh" class="visual" pos="0 -0.0424 0.0306" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_no_horn_v1" material="servo_black"/>
              <geom type="mesh" class="visual" pos="0 -0.028 0.0181" quat="0.5 -0.5 -0.5 -0.5" mesh="wrist_roll_pitch_so101_v2" rgba="{rgba_main}"/>

              <body name="{prefix}gripper" pos="0 -0.0611 0.0181" quat="0.0172091 -0.0172091 0.706897 0.706897">
                <joint axis="0 0 1" name="{prefix}wrist_roll" type="hinge" range="-2.7438473 2.84120631" class="sts3215"/>
                <inertial pos="0.000213627 0.000245138 -0.025187" mass="0.087" fullinertia="2.75087e-05 4.33657e-05 3.45059e-05 -3.35241e-07 -5.7352e-06 -5.17847e-08"/>
                <geom type="mesh" class="visual" pos="0.0077 0.0001 -0.0234" quat="0.707107 -0.707107 0 0" mesh="sts3215_03a_v1" material="servo_black"/>
                <geom type="mesh" class="visual" pos="0 -0.000218214 0.000949706" quat="0 1 0 0" mesh="wrist_roll_follower_so101_v1" rgba="{rgba_main}"/>
                <!-- Bottom Fixed Jaw Elastomeric Rubber Tape Pad -->
                <geom name="{prefix}fixed_rubber" type="box" pos="-0.0110 0.0 -0.0750" size="{pad_thick} 0.0140 0.0220" rgba="{rubber_rgba}" friction="{mu_str}" condim="4" priority="2" solref="0.006 1.0" solimp="0.90 0.98 0.001" contype="2" conaffinity="2"/>{fixed_rib_xml}
                <site group="3" name="{prefix}gripperframe" pos="-0.004 0.0 -0.075" quat="0.707107 0 0.707107 0"/>

                <body name="{prefix}wrist_camera_mount" pos="-0.0150 0.0240 -0.0315" quat="0.499798 -0.500200 0.499802 -0.500200">
                  <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                  <geom type="mesh" class="visual" mesh="wrist_camera_mount_so101_v1" rgba="{rgba_main}"/>
                  <body name="{prefix}wrist_camera" pos="-0.04941 -0.03813 0.0175" quat="0.379787 -0.596458 -0.379788 -0.596456">
                    <inertial pos="0 0 0" mass="0.015" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom type="mesh" class="visual" mesh="wrist_camera_so101_v1" material="servo_black"/>
                    <camera name="{prefix}wrist" pos="0 0 0.024" quat="0.091069 0.715304 0.692136 -0.031529" fovy="70"/>
                  </body>
                </body>

                <body name="{prefix}moving_jaw" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 0 0">
                  <joint axis="0 0 1" name="{prefix}gripper" type="hinge" range="-0.17453298 1.7453292" class="sts3215"/>
                  <inertial pos="-0.00157495 -0.0300244 0.0192755" mass="0.012" fullinertia="6.61427e-06 1.89032e-06 5.28738e-06 -3.19807e-07 -5.90717e-09 -1.09945e-07"/>
                  <geom type="mesh" class="visual" pos="0 0 0.0189" quat="1 0 0 0" mesh="moving_jaw_so101_v1" rgba="{rgba_main}"/>
                  <!-- Top Moving Jaw Elastomeric Rubber Tape Pad -->
                  <geom name="{prefix}moving_rubber" type="box" pos="-0.0080 -0.0525 0.0188" size="{pad_thick} 0.0220 0.0140" rgba="{rubber_rgba}" friction="{mu_str}" condim="4" priority="2" solref="0.006 1.0" solimp="0.90 0.98 0.001" contype="2" conaffinity="2"/>{moving_rib_xml}
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""


def make_paraballoon_xml(use_rubber_tape: bool = True) -> tuple[str, str, str]:
    """パラバルーンの (worldbody_nodes_xml, deformable_flex_xml, equality_xml) を生成する。
    外周ハンドルノード pb_r5_{2k} には <connect> を一切使わず、布の折り返しヘム (hem_capsule) コリジョンのみを配置する。
    """
    body_lines: list[str] = []
    mu_str = "3.2 0.10 0.01" if use_rubber_tape else "0.18 0.005 0.0005"

    # Center node pb_c
    body_lines.append(
        f'    <body name="pb_c" pos="0.0 0.0 {INITIAL_RIM_Z + 0.018:.4f}">\n'
        f'      <inertial pos="0 0 0" mass="0.006" diaginertia="2e-6 2e-6 2e-6"/>\n'
        f'      <joint name="pb_c_jx" type="slide" axis="1 0 0" damping="0.22"/>\n'
        f'      <joint name="pb_c_jy" type="slide" axis="0 1 0" damping="0.22"/>\n'
        f'      <joint name="pb_c_jz" type="slide" axis="0 0 1" damping="0.16"/>\n'
        f'      <geom name="pb_c_cap" type="cylinder" size="0.036 0.003" rgba="0.98 0.98 0.99 1.0" contype="1" conaffinity="4"/>\n'
        f'    </body>'
    )

    # 5 concentric rings x 20 angular nodes
    for r_idx, radius in enumerate(RING_RADII, start=1):
        arch_z = INITIAL_RIM_Z + 0.018 * math.cos(0.5 * math.pi * (r_idx / NUM_RINGS))
        node_mass = 0.010 if r_idx == NUM_RINGS else 0.004
        damping_xy = 0.25 if r_idx == NUM_RINGS else 0.16
        damping_z = 0.20 if r_idx == NUM_RINGS else 0.12
        col_radius = 0.018 if r_idx == 1 else (0.022 if r_idx < NUM_RINGS else 0.014)
        for j in range(NUM_ANGLES):
            angle = j * (2.0 * math.pi / NUM_ANGLES)
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            bname = f"pb_r{r_idx}_{j}"
            hem_geom = ""
            if r_idx == NUM_RINGS and j % 2 == 0:
                # Tangential direction across the gripper jaws: (-sin(angle), cos(angle), 0)
                tx = -0.012 * math.sin(angle)
                ty = 0.012 * math.cos(angle)
                # Physical fabric hem capsule pinched by the top & bottom rubber-taped jaws!
                hem_geom = (
                    f'\n      <geom name="{bname}_hem" type="capsule" '
                    f'fromto="{-tx:.5f} {-ty:.5f} 0.0 {tx:.5f} {ty:.5f} 0.0" size="0.0024" '
                    f'rgba="0.96 0.96 0.98 1.0" friction="{mu_str}" condim="4" priority="2" '
                    f'solref="0.006 1.0" solimp="0.90 0.98 0.001" contype="2" conaffinity="2"/>'
                )
            body_lines.append(
                f'    <body name="{bname}" pos="{x:.5f} {y:.5f} {arch_z:.4f}">\n'
                f'      <inertial pos="0 0 0" mass="{node_mass}" diaginertia="1.5e-6 1.5e-6 1.5e-6"/>\n'
                f'      <joint name="{bname}_jx" type="slide" axis="1 0 0" damping="{damping_xy}"/>\n'
                f'      <joint name="{bname}_jy" type="slide" axis="0 1 0" damping="{damping_xy}"/>\n'
                f'      <joint name="{bname}_jz" type="slide" axis="0 0 1" damping="{damping_z}"/>\n'
                f'      <geom name="{bname}_col" type="sphere" size="{col_radius:.3f}" group="3" contype="1" conaffinity="4" friction="0.3 0.01 0.001" solref="0.008 0.5"/>{hem_geom}\n'
                f'    </body>'
            )

    # Build 10 rainbow sector <flex> elements sharing boundary nodes
    flex_lines: list[str] = ["  <deformable>"]
    eq_lines: list[str] = ["  <equality>"]

    for k in range(NUM_ARMS):
        color_name, rgba_str = SECTOR_COLORS[k]
        j0 = (2 * k) % NUM_ANGLES
        j1 = (2 * k + 1) % NUM_ANGLES
        j2 = (2 * k + 2) % NUM_ANGLES

        sector_bodies = ["pb_c"]
        for r_idx in range(1, NUM_RINGS + 1):
            sector_bodies.append(f"pb_r{r_idx}_{j0}")
            sector_bodies.append(f"pb_r{r_idx}_{j1}")
            sector_bodies.append(f"pb_r{r_idx}_{j2}")

        elems: list[str] = []
        elems.append("0 1 2")
        elems.append("0 2 3")
        for r_idx in range(1, NUM_RINGS):
            b_in = 3 * (r_idx - 1) + 1
            b_out = 3 * r_idx + 1
            elems.append(f"{b_in} {b_out} {b_out + 1}")
            elems.append(f"{b_in} {b_out + 1} {b_in + 1}")
            elems.append(f"{b_in + 1} {b_out + 1} {b_out + 2}")
            elems.append(f"{b_in + 1} {b_out + 2} {b_in + 2}")

        flex_name = f"paraballoon_{color_name}"
        body_attr = " ".join(sector_bodies)
        elem_attr = " ".join(elems)
        flex_lines.append(
            f'    <flex name="{flex_name}" dim="2" radius="0.0025" rgba="{rgba_str}" '
            f'body="{body_attr}" element="{elem_attr}">\n'
            f'      <elasticity damping="0.015"/>\n'
            f'    </flex>'
        )
        eq_lines.append(f'    <flex flex="{flex_name}" solref="0.022 0.85" solimp="0.72 0.94 0.008"/>')

    flex_lines.append("  </deformable>")
    # ZERO <connect> constraints between arms and cloth! 100% physical contact & rubber friction!
    eq_lines.append("  </equality>")
    return "\n".join(body_lines), "\n".join(flex_lines), "\n".join(eq_lines)


def make_popcorn_balls_xml() -> str:
    """パラバルーンの上で跳ねる軽量カラフル・ポップコーンボールを生成する。"""
    ball_configs = [
        ("ball_0", 0.09, 0.03, 0.305, "1.00 0.30 0.35 1.0"),
        ("ball_1", -0.08, 0.07, 0.305, "1.00 0.85 0.15 1.0"),
        ("ball_2", -0.03, -0.10, 0.305, "0.20 0.90 0.45 1.0"),
        ("ball_3", 0.07, -0.08, 0.305, "0.25 0.70 1.00 1.0"),
        ("ball_4", 0.02, 0.11, 0.305, "0.95 0.35 0.90 1.0"),
        ("ball_5", -0.10, -0.02, 0.305, "1.00 0.58 0.15 1.0"),
    ]
    lines = ["    <!-- Colorful Popcorn Balls on the Para-Balloon -->"]
    for name, bx, by, bz, rgba in ball_configs:
        lines.append(
            f'    <body name="{name}" pos="{bx:.3f} {by:.3f} {bz:.3f}">\n'
            f'      <freejoint name="{name}_jnt"/>\n'
            f'      <inertial pos="0 0 0" mass="0.005" diaginertia="1.2e-6 1.2e-6 1.2e-6"/>\n'
            f'      <geom name="{name}_geom" type="sphere" size="0.022" rgba="{rgba}" '
            f'contype="4" conaffinity="5" friction="0.20 0.005 0.001" solref="0.006 0.45"/>\n'
            f'    </body>'
        )
    return "\n".join(lines)


def build_scene_xml(use_rubber_tape: bool = True) -> str:
    arm_xmls: list[str] = []
    pedestal_xmls: list[str] = ["    <!-- Circular Pedestals for 10 SO-101 Arms -->"]

    joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    ranges = (
        "-1.91986 1.91986",
        "-1.74533 1.74533",
        "-1.69 1.69",
        "-1.65806 1.65806",
        "-2.74385 2.84121",
        "-0.17453 1.74533",
    )
    actuators: list[str] = []
    impratio = "30" if use_rubber_tape else "1"

    for k in range(NUM_ARMS):
        theta = k * (2.0 * math.pi / NUM_ARMS)
        bx = BASE_RADIUS * math.cos(theta)
        by = BASE_RADIUS * math.sin(theta)
        yaw = theta + math.pi
        qw = math.cos(yaw / 2.0)
        qz = math.sin(yaw / 2.0)

        _, rgba_str = SECTOR_COLORS[k]
        pedestal_xmls.append(
            f'    <body name="pedestal_{k}" pos="{bx:.4f} {by:.4f} {BASE_Z / 2.0:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}">\n'
            f'      <geom name="pedestal_geom_{k}" type="cylinder" size="0.058 {BASE_Z / 2.0:.4f}" rgba="0.20 0.23 0.28 1.0" contype="0" conaffinity="0"/>\n'
            f'      <geom name="pedestal_ring_{k}" type="cylinder" size="0.062 0.004" pos="0 0 {BASE_Z / 2.0 - 0.004:.4f}" rgba="{rgba_str}" contype="0" conaffinity="0"/>\n'
            f'    </body>'
        )
        arm_xmls.append(
            make_arm_body_xml(
                arm_idx=k,
                pos=f"{bx:.5f} {by:.5f} {BASE_Z:.5f}",
                quat=f"{qw:.6f} 0 0 {qz:.6f}",
                rgba_main=rgba_str,
                use_rubber_tape=use_rubber_tape,
            )
        )
        for j, r in zip(joints, ranges):
            if j == "gripper":
                actuators.append(
                    f'    <position class="sts3215" name="arm_{k}_{j}" joint="arm_{k}_{j}" kp="130" forcerange="-8.5 8.5" ctrlrange="{r}"/>'
                )
            else:
                actuators.append(
                    f'    <position class="sts3215" name="arm_{k}_{j}" joint="arm_{k}_{j}" forcerange="-5.5 5.5" ctrlrange="{r}"/>'
                )

    pb_bodies_xml, pb_flex_xml, pb_eq_xml = make_paraballoon_xml(use_rubber_tape=use_rubber_tape)
    balls_xml = make_popcorn_balls_xml()
    pedestals_block = "\n".join(pedestal_xmls)
    arms_block = "\n".join(arm_xmls)
    actuators_block = "\n".join(actuators)

    return f"""<?xml version="1.0" ?>
<mujoco model="so101_10arm_paraballoon_frictional_grasp">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="{impratio}" solver="Newton" iterations="35" noslip_iterations="2"/>

  <visual>
    <headlight diffuse="0.62 0.62 0.62" ambient="0.38 0.38 0.40" specular="0.22 0.22 0.22"/>
    <rgba haze="0.10 0.15 0.22 1"/>
    <global azimuth="135" elevation="-28" offwidth="1280" offheight="720"/>
    <map force="0.1" zfar="10"/>
  </visual>

  <default>
    <default class="so101_arm">
      <joint damping="1.0" frictionloss="0.08" armature="0.005"/>
      <position kp="85"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="collision">
        <geom group="3" friction="0.8 0.02 0.002" condim="4"/>
      </default>
    </default>
    <default class="sts3215">
      <geom contype="0" conaffinity="0"/>
      <joint damping="0.70" frictionloss="0.05" armature="0.028"/>
      <position kp="90.0" kv="3.8" forcerange="-5.5 5.5"/>
    </default>
  </default>

  <asset>
    <mesh file="waveshare_mounting_plate_so101_v2.stl"/>
    <mesh file="sts3215_03a_v1.stl"/>
    <mesh file="motor_holder_so101_base_v1.stl"/>
    <mesh file="wrist_roll_follower_so101_v1.stl"/>
    <mesh file="moving_jaw_so101_v1.stl"/>
    <mesh file="base_motor_holder_so101_v1.stl"/>
    <mesh file="upper_arm_so101_v1.stl"/>
    <mesh file="wrist_roll_pitch_so101_v2.stl"/>
    <mesh file="under_arm_so101_v1.stl"/>
    <mesh file="rotation_pitch_so101_v1.stl"/>
    <mesh file="motor_holder_so101_wrist_v1.stl"/>
    <mesh file="sts3215_03a_no_horn_v1.stl"/>
    <mesh file="base_so101_v2.stl"/>
    <mesh file="wrist_camera_mount_so101_v1.stl" scale="0.001 0.001 0.001"/>
    <mesh file="wrist_camera_so101_v1.stl"/>

    <texture type="skybox" builtin="gradient" rgb1="0.22 0.34 0.52" rgb2="0.06 0.09 0.15" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.18 0.22 0.28" rgb2="0.13 0.16 0.21" markrgb="0.38 0.44 0.52" width="512" height="512"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="4 4" reflectance="0.14"/>
    <material name="servo_black" rgba="0.12 0.12 0.14 1.0" specular="0.25"/>
  </asset>

  <worldbody>
    <light pos="0.0 0.0 2.4" dir="0 0 -1" directional="true" diffuse="0.78 0.78 0.76"/>
    <light pos="1.2 1.0 1.6" dir="-0.5 -0.4 -1" directional="false" diffuse="0.42 0.42 0.46"/>
    <light pos="-1.2 -1.0 1.6" dir="0.5 0.4 -1" directional="false" diffuse="0.38 0.40 0.45"/>
    <geom name="floor" size="2.0 2.0 0.05" pos="0 0 0" type="plane" material="groundplane" contype="1" conaffinity="7" friction="0.8 0.01 0.001"/>

    <!-- Center stage ring marker -->
    <site name="stage_center" pos="0 0 0.002" type="cylinder" size="0.72 0.001" rgba="0.35 0.45 0.60 0.25"/>

    <!-- Overview & Multi-Angle Cameras -->
    <camera name="overview" pos="1.38 -1.05 0.98" xyaxes="0.606 0.795 0 -0.365 0.278 0.889" fovy="46"/>
    <camera name="top" pos="0.0 0.0 1.95" xyaxes="1 0 0 0 1 0" fovy="48"/>
    <camera name="low_side" pos="1.42 0.0 0.36" xyaxes="0 1 0 -0.14 0 0.99" fovy="44"/>
    <camera name="grip_closeup" pos="0.46 -0.24 0.34" xyaxes="0.52 0.85 0 -0.26 0.16 0.95" fovy="34"/>

{pedestals_block}
{arms_block}
{pb_bodies_xml}
{balls_xml}
  </worldbody>

{pb_flex_xml}
{pb_eq_xml}

  <actuator>
{actuators_block}
  </actuator>
</mujoco>
"""


def main() -> None:
    out_path = SO101_SIM_DIR / "scene_paraballoon_10arms.xml"
    out_path.write_text(build_scene_xml(use_rubber_tape=True), encoding="utf-8")
    print(f"Generated {out_path} (100% physical contact & rubber-tape friction grasp, zero <connect> cheats)")


if __name__ == "__main__":
    main()
