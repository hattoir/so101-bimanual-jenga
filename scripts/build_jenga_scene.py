"""双腕 SO-101 (Left / Right) + 5段15本ジェンガタワーの物理ワールド MJCF 生成スクリプト。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SO101_SIM_DIR = ROOT / "sim" / "SO-ARM100" / "Simulation" / "SO101"


def make_arm_body_xml(prefix: str, pos: str, quat: str, rgba_main: str) -> str:
    """指定プレフィックス (left_ / right_) で SO-101 アームの body ツリーを生成する。
    全リンク・カメラ・爪先端(-0.1045m)まで完全な物理コリジョンを持ち、ジェンガの透過(貫通)を一切許さない。
    """
    if prefix == "right_":
        arm_col_bits = 'contype="4" conaffinity="3"'
        jaw_col_attr = f'{arm_col_bits} priority="2" friction="1.5 0.03 0.003" condim="4"'
        poker_xml = f"""
                <geom name="{prefix}poker_tip_geom" type="box" class="collision" pos="0.0 0.0 -0.150" size="0.0060 0.0025 0.0035" {arm_col_bits} priority="2" friction="0.25 0.005 0.0005" condim="4"/>
                <geom name="{prefix}poker_shaft_geom" type="box" class="collision" pos="0.0 0.0 -0.125" size="0.0035 0.0025 0.025" {arm_col_bits} friction="0.25 0.005 0.0005" condim="4"/>
                <geom type="box" class="visual" pos="0.0 0.0 -0.125" size="0.0035 0.0025 0.028" rgba="0.18 0.18 0.22 1.0"/>"""
    else:
        arm_col_bits = 'contype="2" conaffinity="5"'
        jaw_col_attr = f'{arm_col_bits} priority="2" friction="2.8 0.06 0.006" condim="4" solref="0.005 1"'
        poker_xml = ""
    return f"""
    <!-- ==================== {prefix.upper()} SO-101 ARM ==================== -->
    <body name="{prefix}base" pos="{pos}" quat="{quat}" childclass="so101_arm">
      <inertial pos="0.0137179 -5.19711e-05 0.0334843" mass="0.147" fullinertia="0.000114686 0.000136117 0.000130364 -4.59787e-07 4.97151e-06 9.75275e-08"/>
      <geom type="mesh" class="visual" pos="-0.00636471 -9.94414e-05 -0.0024" quat="0.5 0.5 0.5 0.5" mesh="base_motor_holder_so101_v1" rgba="{rgba_main}"/>
      <geom type="mesh" class="visual" pos="-0.00636471 -8.97657e-09 -0.0024" quat="0.5 0.5 0.5 0.5" mesh="base_so101_v2" rgba="{rgba_main}"/>
      <geom type="mesh" class="visual" pos="0.0263353 -8.97657e-09 0.0437" quat="1 0 0 0" mesh="sts3215_03a_v1" material="servo_black"/>
      <geom type="mesh" class="visual" pos="-0.0309827 -0.000199441 0.0474" quat="0.5 0.5 0.5 0.5" mesh="waveshare_mounting_plate_so101_v2" rgba="{rgba_main}"/>
      <geom name="{prefix}base_col" type="box" class="collision" pos="0.015 0 0.034" size="0.042 0.045 0.034" {arm_col_bits}/>
      <site group="3" name="{prefix}baseframe" pos="0 0 0" quat="1 0 0 0"/>

      <body name="{prefix}shoulder" pos="0.0388353 -8.97657e-09 0.0624" quat="3.56167e-16 1.22818e-15 -1 -4.14635e-16">
        <joint axis="0 0 1" name="{prefix}shoulder_pan" type="hinge" range="-1.91986218 1.91986218" class="sts3215"/>
        <inertial pos="-0.0307604 -1.66727e-05 -0.0252713" mass="0.100006" fullinertia="8.3759e-05 8.10403e-05 2.39783e-05 7.55525e-08 -1.16342e-06 1.54663e-07"/>
        <geom type="mesh" class="visual" pos="-0.0303992 0.000422241 -0.0417" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_v1" material="servo_black"/>
        <geom type="mesh" class="visual" pos="-0.0675992 -0.000177759 0.0158499" quat="0.5 0.5 -0.5 0.5" mesh="motor_holder_so101_base_v1" rgba="{rgba_main}"/>
        <geom type="mesh" class="visual" pos="0.0122008 2.22413e-05 0.0464" quat="0.707107 -0.707107 0 0" mesh="rotation_pitch_so101_v1" rgba="{rgba_main}"/>
        <geom name="{prefix}shoulder_col" type="box" class="collision" pos="-0.020 0 -0.010" size="0.028 0.024 0.042" {arm_col_bits}/>

        <body name="{prefix}upper_arm" pos="-0.0303992 -0.0182778 -0.0542" quat="0.5 -0.5 -0.5 -0.5">
          <joint axis="0 0 1" name="{prefix}shoulder_lift" type="hinge" range="-1.74532925 1.74532925" class="sts3215"/>
          <inertial pos="-0.0898471 -0.00838224 0.0184089" mass="0.103" fullinertia="4.08002e-05 0.000147318 0.000142487 -1.97819e-05 -4.03016e-08 8.97326e-09"/>
          <geom type="mesh" class="visual" pos="-0.11257 -0.0155 0.0187" quat="0 -0.707107 0.707107 0" mesh="sts3215_03a_v1" material="servo_black"/>
          <geom type="mesh" class="visual" pos="-0.065085 0.012 0.0182" quat="0 1 0 0" mesh="upper_arm_so101_v1" rgba="{rgba_main}"/>
          <geom name="{prefix}upper_arm_col" type="box" class="collision" pos="-0.060 0.0 0.018" size="0.065 0.016 0.022" {arm_col_bits}/>

          <body name="{prefix}lower_arm" pos="-0.11257 -0.028 0" quat="0.707107 0 0 0.707107">
            <joint axis="0 0 1" name="{prefix}elbow_flex" type="hinge" range="-1.69 1.69" class="sts3215"/>
            <inertial pos="-0.0980701 0.00324376 0.0182831" mass="0.104" fullinertia="2.87438e-05 0.000159844 0.00014529 7.41152e-06 1.26409e-06 -4.90188e-08"/>
            <geom type="mesh" class="visual" pos="-0.0648499 -0.032 0.0182" quat="0 1 0 0" mesh="under_arm_so101_v1" rgba="{rgba_main}"/>
            <geom type="mesh" class="visual" pos="-0.0648499 -0.032 0.018" quat="0 -1 0 0" mesh="motor_holder_so101_wrist_v1" rgba="{rgba_main}"/>
            <geom type="mesh" class="visual" pos="-0.1224 0.0052 0.0187" quat="0 0 1 0" mesh="sts3215_03a_v1" material="servo_black"/>
            <geom name="{prefix}lower_arm_col" type="box" class="collision" pos="-0.065 0.0 0.018" size="0.065 0.016 0.022" {arm_col_bits}/>

            <body name="{prefix}wrist" pos="-0.1349 0.0052 0" quat="0.707107 0 0 -0.707107">
              <joint axis="0 0 1" name="{prefix}wrist_flex" type="hinge" range="-1.65806285 1.65806273" class="sts3215"/>
              <inertial pos="-0.000103312 -0.0386143 0.0281156" mass="0.079" fullinertia="3.68263e-05 2.5391e-05 2.1e-05 1.7893e-08 -5.28128e-08 3.6412e-06"/>
              <geom type="mesh" class="visual" pos="0 -0.0424 0.0306" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_no_horn_v1" material="servo_black"/>
              <geom type="mesh" class="visual" pos="0 -0.028 0.0181" quat="0.5 -0.5 -0.5 -0.5" mesh="wrist_roll_pitch_so101_v2" rgba="{rgba_main}"/>
              <geom name="{prefix}wrist_col" type="box" class="collision" pos="0 -0.030 0.022" size="0.018 0.032 0.026" {arm_col_bits}/>

              <body name="{prefix}gripper" pos="0 -0.0611 0.0181" quat="0.0172091 -0.0172091 0.706897 0.706897">
                <joint axis="0 0 1" name="{prefix}wrist_roll" type="hinge" range="-2.7438473 2.84120631" class="sts3215"/>
                <inertial pos="0.000213627 0.000245138 -0.025187" mass="0.087" fullinertia="2.75087e-05 4.33657e-05 3.45059e-05 -3.35241e-07 -5.7352e-06 -5.17847e-08"/>
                <geom type="mesh" class="visual" pos="0.0077 0.0001 -0.0234" quat="0.707107 -0.707107 0 0" mesh="sts3215_03a_v1" material="servo_black"/>
                <geom type="mesh" class="visual" pos="0 -0.000218214 0.000949706" quat="0 1 0 0" mesh="wrist_roll_follower_so101_v1" rgba="{rgba_main}"/>
                <!-- Gripper palm housing + full-length fixed jaw collision pad down to tip z=-0.1045m -->
                <geom name="{prefix}gripper_palm_col" type="box" class="collision" pos="0.0 0.0 -0.022" size="0.028 0.022 0.022" {arm_col_bits}/>
                <geom name="{prefix}fixed_jaw_pad" type="box" class="collision" pos="-0.0135 0 -0.0750" size="0.0045 0.0065 0.0295" {jaw_col_attr}/>{poker_xml}
                <site group="3" name="{prefix}gripperframe" pos="0.002 0.0 -0.072" quat="0.707107 0 0.707107 0"/>
                <site group="3" name="{prefix}poketip" pos="0.0 0.0 -0.152" quat="0.707107 0 0.707107 0"/>

                <body name="{prefix}wrist_camera_mount" pos="-0.0150 0.0240 -0.0315" quat="0.499798 -0.500200 0.499802 -0.500200">
                  <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                  <geom type="mesh" class="visual" mesh="wrist_camera_mount_so101_v1" rgba="{rgba_main}"/>
                  <geom name="{prefix}cam_mount_col" type="box" class="collision" pos="-0.030 -0.024 0.017" size="0.028 0.020 0.016" {arm_col_bits}/>
                  <body name="{prefix}wrist_camera" pos="-0.04941 -0.03813 0.0175" quat="0.379787 -0.596458 -0.379788 -0.596456">
                    <inertial pos="0 0 0" mass="0.015" diaginertia="1e-5 1e-5 1e-5"/>
                    <geom type="mesh" class="visual" mesh="wrist_camera_so101_v1" material="servo_black"/>
                    <geom name="{prefix}cam_col" type="box" class="collision" pos="0 0 0.010" size="0.016 0.016 0.016" {arm_col_bits}/>
                    <camera name="{prefix}wrist" pos="0 0 0.024" quat="0.091069 0.715304 0.692136 -0.031529" fovy="70"/>
                  </body>
                </body>

                <body name="{prefix}moving_jaw" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 0 0">
                  <joint axis="0 0 1" name="{prefix}gripper" type="hinge" range="-0.17453298 1.7453292" class="sts3215"/>
                  <inertial pos="-0.00157495 -0.0300244 0.0192755" mass="0.012" fullinertia="6.61427e-06 1.89032e-06 5.28738e-06 -3.19807e-07 -5.90717e-09 -1.09945e-07"/>
                  <geom type="mesh" class="visual" pos="0 0 0.0189" quat="1 0 0 0" mesh="moving_jaw_so101_v1" rgba="{rgba_main}"/>
                  <!-- Full-length moving jaw collision pad down to tip y=-0.0820m (z=-0.1054m in gripper frame) -->
                  <geom name="{prefix}moving_jaw_pad" type="box" class="collision" pos="-0.0055 -0.0525 0.019" size="0.0045 0.0295 0.0070" {jaw_col_attr}/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""


def make_jenga_tower_xml(
    tower_cx: float = 0.24,
    tower_cy: float = 0.0,
    pedestal_top_z: float = 0.020,
    num_layers: int = 5,
) -> str:
    """5段×3本＝15本のジェンガブロックを生成する。

    寸法:
      長さ L = 72 mm (half = 0.036 m)
      幅   W = 23.6 mm (half = 0.0118 m, ピッチ 24.2 mm で隣接ブロック間に 0.6mm の微小クリアランス)
      高さ H = 16 mm (half = 0.008 m)
    Target block: Layer 3 (0-indexed layer 2, z_center = pedestal_top_z + 2.5*H = 0.060m), 中央ブロック (b_2_1)
      Layer 2 (3段目) は長軸を Y 方向に配置 -> Right アーム(-Y側)が +Y へ押し出し、Left アーム(+Y側)が引き抜く！
    """
    H = 0.016
    hz = H / 2.0
    hl = 0.036
    hw = 0.0117
    pitch = 0.0242

    lines = [
        f'    <!-- Wooden Pedestal under Jenga Tower (flush at -Y=-0.038m for Right Arm Layer-1 clearance, extended to +Y=+0.068m for Layer-1 extraction support) -->',
        f'    <body name="jenga_pedestal" pos="{tower_cx} {tower_cy + 0.015:.4f} {pedestal_top_z / 2.0:.4f}">',
        f'      <geom name="pedestal_geom" type="box" size="0.045 0.053 {pedestal_top_z / 2.0:.4f}" material="pedestal_mat" contype="1" conaffinity="7" friction="0.45 0.01 0.001" condim="4"/>',
        f'    </body>',
        f'    <!-- Target Zone on Top of Layer {num_layers} (invisible to camera for zero color cheating) -->',
        f'    <site name="tower_top_goal" pos="{tower_cx} {tower_cy} {pedestal_top_z + num_layers * H + hz:.4f}" size="0.036 0.012 0.002" type="box" rgba="0.15 0.85 0.35 0.0"/>',
    ]

    for layer in range(num_layers):
        zc = pedestal_top_z + layer * H + hz
        # Even layers (0, 2, 4) have long axis along Y!
        # That way Layer 2 (3rd layer from bottom, zc = 0.060m) has blocks running along Y!
        along_y = (layer % 2 == 0)
        for idx in range(3):
            offset = (idx - 1) * pitch
            bname = f"jenga_{layer}_{idx}"
            is_target = (layer == 2 and idx == 1)

            if along_y:
                bx = tower_cx + offset
                by = tower_cy
                sx, sy, sz = hw, hl, hz
                diag_i = "1.08e-5 1.88e-6 1.15e-5"
            else:
                bx = tower_cx
                by = tower_cy + offset
                sx, sy, sz = hl, hw, hz
                diag_i = "1.88e-6 1.08e-5 1.15e-5"

            # All 15 Jenga blocks have real wood mass (24g), gravity (-9.81 m/s^2), and full arm/block collision!
            mass = "0.024"
            if is_target:
                mat_attr = 'material="jenga_target_mat" priority="1"'
                # Realistic wood tolerance (~80 microns) & smooth polished beechwood sliding friction
                sz_blk = hz - 0.00008
                fric = "0.14 0.003 0.0003"
            else:
                mat_name = "jenga_wood_light" if (layer + idx) % 2 == 0 else "jenga_wood_warm"
                mat_attr = f'material="{mat_name}"'
                sz_blk = hz
                fric = "0.28 0.005 0.0005"

            lines.append(
                f'    <body name="{bname}" pos="{bx:.5f} {by:.5f} {zc:.5f}">'
                f'\n      <freejoint name="{bname}_jnt"/>'
                f'\n      <inertial pos="0 0 0" mass="{mass}" diaginertia="{diag_i}"/>'
                f'\n      <geom name="{bname}_geom" type="box" size="{sx:.5f} {sy:.5f} {sz_blk:.5f}" {mat_attr} contype="1" conaffinity="7" friction="{fric}" condim="4" solref="0.005 1"/>'
                f'\n    </body>'
            )

    return "\n".join(lines)


def build_scene_xml() -> str:
    left_arm = make_arm_body_xml(
        prefix="left_",
        pos="0.24 0.270 0.065",
        quat="0.70710678 0 0 -0.70710678",  # Facing -Y toward the Jenga tower (mounted on 6.5cm riser so full-length jaws clear Layer 2 & Layer 5)
        rgba_main="1.0 0.82 0.12 1.0",     # Classic SO-101 Yellow
    )
    right_arm = make_arm_body_xml(
        prefix="right_",
        pos="0.24 -0.420 0.0",
        quat="0.70710678 0 0 0.70710678",  # Facing +Y toward the Jenga tower
        rgba_main="0.20 0.68 0.95 1.0",    # Distinct Cyan/Blue for Right Stabilizer/Pusher Arm
    )
    jenga_tower = make_jenga_tower_xml()

    joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    ranges = (
        "-1.91986 1.91986",
        "-1.74533 1.74533",
        "-1.69 1.69",
        "-1.65806 1.65806",
        "-2.74385 2.84121",
        "-0.17453 1.74533",
    )
    actuators = []
    for prefix in ("left_", "right_"):
        for j, r in zip(joints, ranges):
            actuators.append(
                f'    <position class="sts3215" name="{prefix}{j}" joint="{prefix}{j}" forcerange="-3.35 3.35" ctrlrange="{r}"/>'
            )
    actuator_xml = "\n".join(actuators)

    return f"""<?xml version="1.0" ?>
<mujoco model="so101_bimanual_jenga">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" solver="Newton" iterations="60"/>

  <visual>
    <headlight diffuse="0.60 0.60 0.60" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
    <rgba haze="0.12 0.18 0.26 1"/>
    <global azimuth="180" elevation="-22" offwidth="640" offheight="480"/>
  </visual>

  <default>
    <default class="so101_arm">
      <joint damping="1.0" frictionloss="0.1" armature="0.005"/>
      <position kp="65"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="collision">
        <geom group="3" friction="0.8 0.02 0.002" condim="4"/>
      </default>
    </default>
    <default class="sts3215">
      <geom contype="0" conaffinity="0"/>
      <joint damping="0.65" frictionloss="0.052" armature="0.028"/>
      <position kp="65.0" kv="2.8" forcerange="-3.35 3.35"/>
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

    <texture type="skybox" builtin="gradient" rgb1="0.25 0.36 0.48" rgb2="0.06 0.09 0.14" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.20 0.25 0.30" rgb2="0.14 0.18 0.22" markrgb="0.45 0.50 0.55" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="6 6" reflectance="0.12"/>
    <material name="servo_black" rgba="0.12 0.12 0.14 1.0" specular="0.2"/>
    <material name="pedestal_mat" rgba="0.32 0.22 0.14 1.0" specular="0.1"/>
    <material name="jenga_wood_light" rgba="0.86 0.72 0.50 1.0" specular="0.04" shininess="0.1"/>
    <material name="jenga_wood_warm" rgba="0.74 0.58 0.36 1.0" specular="0.04" shininess="0.1"/>
    <material name="jenga_target_mat" rgba="0.86 0.72 0.50 1.0" specular="0.04" shininess="0.1"/>
  </asset>

  <worldbody>
    <light pos="0.45 -0.25 1.4" dir="-0.25 0.20 -1" directional="true" diffuse="0.65 0.65 0.62"/>
    <light pos="0.65 0.35 1.2" dir="-0.4 -0.2 -1" directional="false" diffuse="0.35 0.35 0.38"/>
    <light pos="0.65 -0.35 1.2" dir="-0.4 0.2 -1" directional="false" diffuse="0.35 0.35 0.38"/>
    <geom name="floor" size="1.2 1.2 0.05" pos="0 0 0" type="plane" material="groundplane" contype="1" conaffinity="7" friction="0.8 0.01 0.001"/>

    <!-- Overview Cameras -->
    <camera name="front" pos="0.74 0.0 0.34" xyaxes="0 1 0 -0.42 0 0.91" fovy="48"/>
    <camera name="top" pos="0.24 0.0 0.68" xyaxes="0 -1 0 1 0 0" fovy="52"/>
    <camera name="angle" pos="0.64 -0.34 0.36" xyaxes="0.55 0.83 0 -0.38 0.25 0.89" fovy="48"/>
    <!-- Dedicated Real-Game Vision Cameras (No color cheating: zooms into Layer 1/3 holes & Layer 6 slots) -->
    <camera name="tower_face" pos="0.36 -0.20 0.115" xyaxes="0.857 0.514 0 -0.148 0.246 0.958" fovy="36"/>
    <camera name="tower_top" pos="0.24 0.0 0.36" xyaxes="0 -1 0 1 0 0" fovy="38"/>

    <!-- Riser Stand for Left SO-101 Arm -->
    <body name="left_arm_riser" pos="0.24 0.280 0.0325">
      <geom name="left_riser_geom" type="box" size="0.055 0.065 0.0325" rgba="0.22 0.24 0.28 1.0" contype="1" conaffinity="7"/>
    </body>

{left_arm}
{right_arm}
{jenga_tower}
  </worldbody>

  <actuator>
{actuator_xml}
  </actuator>
</mujoco>
"""


def main() -> None:
    out_path = SO101_SIM_DIR / "scene_bimanual_jenga.xml"
    out_path.write_text(build_scene_xml(), encoding="utf-8")
    print(f"Generated {out_path}")


if __name__ == "__main__":
    main()
