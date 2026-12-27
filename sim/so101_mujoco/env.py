"""LeRobot EnvHub / Gymnasium MuJoCo environment for SO-101 Follower tabletop manipulation."""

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

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

MOTOR_NAMES: tuple[str, ...] = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

LEROBOT_SIM: dict[str, Any] = {
    "fps": 30,
    "control_mode": "position",
    "semantics": "so101-position-v1",
    "state_names": list(MOTOR_NAMES),
    "action_names": list(MOTOR_NAMES),
    "robot_type": "so101_follower",
}

DEFAULT_SCENE_XML = (
    Path(__file__).resolve().parent.parent
    / "SO-ARM100"
    / "Simulation"
    / "SO101"
    / "scene_tabletop.xml"
)


class SO101TabletopMuJoCoEnv(gym.Env):
    """SO-101 6-DoF tabletop pick-and-place environment in MuJoCo.

    Matches the physical `so101_follower` observation and action conventions:
      - Joints 0..4 (`shoulder_pan`..`wrist_roll`): normalized in [-100, 100]
      - Joint 5 (`gripper`): normalized in [0, 100] (0=closed, 100=open)
      - Camera `wrist`: (480, 640, 3) uint8 RGB
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    def __init__(
        self,
        xml_path: str | Path | None = None,
        fps: int = 30,
        image_width: int = 640,
        image_height: int = 480,
        cameras: tuple[str, ...] = ("wrist",),
        max_episode_steps: int = 300,
        show_viewer: bool | None = None,
        task_description: str = "Pick up the red cube",
    ) -> None:
        super().__init__()
        self.xml_path = Path(xml_path) if xml_path else DEFAULT_SCENE_XML
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MuJoCo scene XML not found: {self.xml_path}")

        self.fps = fps
        self.image_width = image_width
        self.image_height = image_height
        self.camera_names = tuple(cameras)
        self._max_episode_steps = max_episode_steps
        self.task = "pick_red_cube"
        self.task_description = task_description
        if show_viewer is None:
            show_viewer = os.environ.get("SO101_SIM_VIEWER", "0") in ("1", "true", "True")
        self.show_viewer = show_viewer

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.n_substeps = max(1, int(round((1.0 / self.fps) / self.model.opt.timestep)))

        self._joint_qpos_Indices = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                ]
                for jname in JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self._joint_ranges = np.array(
            [
                self.model.jnt_range[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                ]
                for jname in JOINT_NAMES
            ],
            dtype=np.float64,
        )
        self._cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube_red")
        self._cube_jnt_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_red_joint"
        )
        self._cube_qpos_adr = (
            self.model.jnt_qposadr[self._cube_jnt_id] if self._cube_jnt_id >= 0 else -1
        )
        self._grip_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
        )
        self._goal_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site"
        )

        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any = None
        self._step_count = 0

        low = np.array([-100.0, -100.0, -100.0, -100.0, -100.0, 0.0], dtype=np.float32)
        high = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, shape=(6,), dtype=np.float32)

        pixel_spaces = {
            cam: spaces.Box(
                low=0,
                high=255,
                shape=(self.image_height, self.image_width, 3),
                dtype=np.uint8,
            )
            for cam in self.camera_names
        }
        self.observation_space = spaces.Dict(
            {
                "agent_pos": spaces.Box(low=low, high=high, shape=(6,), dtype=np.float32),
                "pixels": spaces.Dict(pixel_spaces),
            }
        )

    def norm_to_rad(self, norm_vals: np.ndarray) -> np.ndarray:
        """Convert LeRobot normalized joint values ([-100,100] / [0,100]) to radians."""
        norm = np.asarray(norm_vals, dtype=np.float64)
        rads = np.zeros(6, dtype=np.float64)
        # First 5 joints: [-100, 100] -> [range_min, range_max]
        for i in range(5):
            rmin, rmax = self._joint_ranges[i]
            t = np.clip((norm[i] + 100.0) / 200.0, 0.0, 1.0)
            rads[i] = rmin + t * (rmax - rmin)
        # Gripper (index 5): [0, 100] -> [range_min, range_max]
        rmin, rmax = self._joint_ranges[5]
        t = np.clip(norm[5] / 100.0, 0.0, 1.0)
        rads[5] = rmin + t * (rmax - rmin)
        return rads

    def rad_to_norm(self, rad_vals: np.ndarray) -> np.ndarray:
        """Convert MuJoCo joint radians to LeRobot normalized joint values."""
        rads = np.asarray(rad_vals, dtype=np.float64)
        norm = np.zeros(6, dtype=np.float32)
        for i in range(5):
            rmin, rmax = self._joint_ranges[i]
            t = (rads[i] - rmin) / max(rmax - rmin, 1e-8)
            norm[i] = float(np.clip(t * 200.0 - 100.0, -100.0, 100.0))
        rmin, rmax = self._joint_ranges[5]
        t = (rads[5] - rmin) / max(rmax - rmin, 1e-8)
        norm[5] = float(np.clip(t * 100.0, 0.0, 100.0))
        return norm

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.image_height, width=self.image_width
            )
        return self._renderer

    def _ensure_viewer(self) -> None:
        if self.show_viewer and self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def render_camera(self, camera_name: str) -> np.ndarray:
        renderer = self._ensure_renderer()
        renderer.update_scene(self.data, camera=camera_name)
        return np.ascontiguousarray(renderer.render(), dtype=np.uint8)

    def _get_obs(self) -> dict[str, Any]:
        qpos_joints = self.data.qpos[self._joint_qpos_Indices]
        agent_pos = self.rad_to_norm(qpos_joints)
        pixels = {cam: self.render_camera(cam) for cam in self.camera_names}
        return {"agent_pos": agent_pos, "pixels": pixels}

    def _compute_reward_and_info(self) -> tuple[float, bool, dict[str, Any]]:
        grip_pos = self.data.site_xpos[self._grip_site_id].copy()
        cube_pos = (
            self.data.xpos[self._cube_body_id].copy()
            if self._cube_body_id >= 0
            else np.array([0.28, 0.0, 0.015])
        )
        goal_pos = (
            self.data.site_xpos[self._goal_site_id].copy()
            if self._goal_site_id >= 0
            else np.array([0.24, 0.12, 0.002])
        )
        dist_grip_cube = float(np.linalg.norm(grip_pos - cube_pos))
        dist_cube_goal = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))
        cube_lifted = float(cube_pos[2] > 0.035)
        reach_reward = max(0.0, 1.0 - np.tanh(5.0 * dist_grip_cube))
        reward = float(0.5 * reach_reward + 0.5 * cube_lifted)
        is_success = bool(cube_pos[2] > 0.035 or dist_grip_cube < 0.035)
        info = {
            "is_success": is_success,
            "task": self.task,
            "metrics": {
                "dist_grip_cube": dist_grip_cube,
                "dist_cube_goal": dist_cube_goal,
                "cube_z": float(cube_pos[2]),
            },
        }
        return reward, is_success, info

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._step_count = 0

        # Home pose looking over the tabletop workspace
        home_norm = np.array([0.0, -20.0, 35.0, 30.0, 0.0, 60.0], dtype=np.float32)
        home_rad = self.norm_to_rad(home_norm)
        self.data.qpos[self._joint_qpos_Indices] = home_rad
        self.data.ctrl[:6] = home_rad

        # Slightly randomize cube position if seed is set
        if self._cube_qpos_adr >= 0:
            dx = float(self.np_random.uniform(-0.015, 0.015))
            dy = float(self.np_random.uniform(-0.020, 0.020))
            self.data.qpos[self._cube_qpos_adr : self._cube_qpos_adr + 3] = [
                0.28 + dx,
                0.0 + dy,
                0.015,
            ]
            self.data.qpos[self._cube_qpos_adr + 3 : self._cube_qpos_adr + 7] = [
                1.0,
                0.0,
                0.0,
                0.0,
            ]

        mujoco.mj_forward(self.model, self.data)
        self._ensure_viewer()
        if self._viewer is not None:
            self._viewer.sync()

        obs = self._get_obs()
        _, _, info = self._compute_reward_and_info()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        target_rad = self.norm_to_rad(action)
        self.data.ctrl[:6] = target_rad
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

        obs = self._get_obs()
        reward, is_success, info = self._compute_reward_and_info()
        terminated = False
        truncated = self._step_count >= self._max_episode_steps
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray:
        cam = "top" if "top" in self.camera_names else self.camera_names[0]
        return self.render_camera(cam)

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


def make_env(
    n_envs: int = 1,
    use_async_envs: bool = False,
    **kwargs: Any,
) -> dict[str, dict[int, gym.vector.VectorEnv]]:
    """LeRobot EnvHub entry point."""
    env_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in {
            "xml_path",
            "fps",
            "image_width",
            "image_height",
            "cameras",
            "max_episode_steps",
            "show_viewer",
            "task_description",
        }
    }
    fns = [lambda: SO101TabletopMuJoCoEnv(**env_kwargs) for _ in range(n_envs)]
    vec_cls = gym.vector.AsyncVectorEnv if (use_async_envs and n_envs > 1) else gym.vector.SyncVectorEnv
    vec_env = vec_cls(fns)
    return {"so101_tabletop": {0: vec_env}}
