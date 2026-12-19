from typing import Any, Dict, Union

import numpy as np
import sapien
import torch

from nebula.core.embodiment.robots import Fetch, Panda
from nebula.core.simulation.engine import BaseEnv
from nebula.core.sensors.camera import CameraConfig
from nebula.utils import sapien_utils
from nebula.utils.building import actors
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs import Pose
from nebula.utils.structs.types import Array, GPUMemoryConfig, SimConfig


@register_env("Dynamic-PressButton-Easy", max_episode_steps=200)
class DynamicPressButtonEasyEnv(BaseEnv):
    """
    **Task Description:**
    A button on the table is active within a fixed time window (lights up green for
    ~60 steps). The robot must press the button while it is active (green).
    The window timing is fixed and predictable.

    **Randomizations:**
    - Window start step randomized (between step 10-30).
    - Button position fixed.

    **Success Conditions:**
    - The TCP is within press distance of the button while the button is active.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    PRESS_DISTANCE = 0.03
    BUTTON_RADIUS = 0.025
    WINDOW_DURATION = 60  # steps the button stays active

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._step_count = 0
        self._window_start = 20
        self._button_active = False
        self._pressed_during_window = False
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(gpu_memory_config=GPUMemoryConfig(
            found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18))

    @property
    def _default_sensor_configs(self):
        base_pose = sapien_utils.look_at(eye=[0.3, 0, 0.2], target=[-0.1, 0, 0])
        base_camera = CameraConfig("base_camera", pose=base_pose, width=512, height=512,
                                   fov=np.pi / 2, near=0.01, far=100)
        hand_camera = CameraConfig(uid="hand_camera",
            pose=sapien.Pose(p=[0, 0, -0.05], q=[0, 0.7071, 0, 0.7071]),
            width=512, height=512, fov=np.pi / 2, near=0.01, far=100,
            mount=self.agent.tcp)
        back_right = CameraConfig(uid="back_right_camera",
            pose=sapien_utils.look_at(eye=[-0.3, -0.3, 0.3], target=[0, 0, 0.1]),
            width=512, height=512, fov=np.pi / 3, near=0.01, far=2.0)
        back_left = CameraConfig(uid="back_left_camera",
            pose=sapien_utils.look_at(eye=[-0.3, 0.3, 0.3], target=[0, 0, 0.1]),
            width=512, height=512, fov=np.pi / 3, near=0.01, far=2.0)
        front_right = CameraConfig(uid="front_right_camera",
            pose=sapien_utils.look_at(eye=[0.5, -0.5, 0.3], target=[0, 0, 0.1]),
            width=512, height=512, fov=np.pi / 3, near=0.01, far=2.0)
        front_left = CameraConfig(uid="front_left_camera",
            pose=sapien_utils.look_at(eye=[0.5, 0.5, 0.3], target=[0, 0, 0.1]),
            width=512, height=512, fov=np.pi / 3, near=0.01, far=2.0)
        return [base_camera, hand_camera, back_right, back_left, front_right, front_left]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, -0.2, 0.2], [0.0, 0.0, 0.2])
        return CameraConfig("render_camera", pose=pose, width=512, height=512,
                            fov=1, near=0.01, far=100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _build_button(self, color, name):
        builder = self.scene.create_actor_builder()
        # Button base (cylinder)
        builder.add_cylinder_collision(radius=self.BUTTON_RADIUS, half_length=0.01)
        builder.add_cylinder_visual(radius=self.BUTTON_RADIUS, half_length=0.01,
            material=sapien.render.RenderMaterial(base_color=color))
        builder.initial_pose = sapien.Pose(p=[0, 0, 0.01])
        return builder.build_kinematic(name=name)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        # Two button visuals: inactive (gray) and active (green)
        self.button_inactive = self._build_button([0.4, 0.4, 0.4, 1.0], "button_inactive")
        self.button_active = self._build_button([0.1, 0.9, 0.1, 1.0], "button_active")

    def _set_button_state(self, active):
        """Show active or inactive button, hide the other."""
        b = self.num_envs
        visible_pos = torch.zeros((b, 3), device=self.device)
        visible_pos[..., 0] = -0.05; visible_pos[..., 2] = 0.01
        hidden_pos = torch.zeros((b, 3), device=self.device)
        hidden_pos[..., 2] = -1

        if active:
            self.button_active.set_pose(Pose.create_from_pq(p=visible_pos, q=[1, 0, 0, 0]))
            self.button_inactive.set_pose(Pose.create_from_pq(p=hidden_pos, q=[1, 0, 0, 0]))
        else:
            self.button_inactive.set_pose(Pose.create_from_pq(p=visible_pos, q=[1, 0, 0, 0]))
            self.button_active.set_pose(Pose.create_from_pq(p=hidden_pos, q=[1, 0, 0, 0]))
        self._button_active = active

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._step_count = 0
            self._pressed_during_window = False
            self._window_start = np.random.randint(10, 31)
            self._set_button_state(False)
            self.task_instruction = "Press the button when it lights up green."

    def _get_button_pos(self):
        return self.button_active.pose.p if self._button_active else self.button_inactive.pose.p

    def step(self, action):
        self._step_count += 1
        window_end = self._window_start + self.WINDOW_DURATION

        # Update button state
        if self._window_start <= self._step_count < window_end:
            if not self._button_active:
                self._set_button_state(True)
        elif self._step_count >= window_end:
            if self._button_active:
                self._set_button_state(False)

        obs, reward, terminated, truncated, info = super().step(action)

        # Check if pressed during active window
        if self._button_active and not self._pressed_during_window:
            tcp_pos = self.agent.tcp.pose.p
            btn_pos = self._get_button_pos()
            dist = torch.linalg.norm(tcp_pos - btn_pos, axis=1)
            if (dist < self.PRESS_DISTANCE).any():
                self._pressed_during_window = True

        return obs, reward, terminated, truncated, info

    def evaluate(self):
        success = torch.tensor([self._pressed_during_window], device=self.device)
        return {"success": success, "button_active": torch.tensor([self._button_active], device=self.device)}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose,
                   button_active=torch.tensor([self._button_active], device=self.device))
        if "state" in self.obs_mode:
            obs.update(button_pos=self._get_button_pos())
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        tcp_pos = self.agent.tcp.pose.p
        btn_pos = self._get_button_pos()
        dist = torch.linalg.norm(tcp_pos - btn_pos, axis=1)
        reward = 1 - torch.tanh(5 * dist)
        if self._button_active:
            reward += 1.0  # bonus for approaching during active window
        reward[info["success"]] = 5.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0
