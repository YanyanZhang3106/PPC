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


# Available light colors and the one that allows pressing
LIGHT_COLORS = [
    ([0.9, 0.1, 0.1, 1.0], "red"),
    ([0.1, 0.9, 0.1, 1.0], "green"),
    ([0.1, 0.1, 0.9, 1.0], "blue"),
    ([0.9, 0.9, 0.1, 1.0], "yellow"),
]


@register_env("Dynamic-PressButton-Hard", max_episode_steps=300)
class DynamicPressButtonHardEnv(BaseEnv):
    """
    **Task Description:**
    The light on the button changes color periodically. The robot should only press
    the button when a specific target color is shown (e.g., green). Pressing during
    the wrong color counts as failure.

    **Randomizations:**
    - Target color randomly selected each episode.
    - Color change timing randomized (every 20-50 steps).
    - Color sequence randomized.

    **Success Conditions:**
    - Button pressed while showing the target color.

    **Failure Conditions:**
    - Button pressed while showing a wrong color.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    PRESS_DISTANCE = 0.03
    BUTTON_RADIUS = 0.025

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._step_count = 0
        self._current_color_idx = 0
        self._target_color_idx = 1  # green by default
        self._next_color_change = 30
        self._pressed_correct = False
        self._pressed_wrong = False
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
        builder.add_cylinder_collision(radius=self.BUTTON_RADIUS, half_length=0.01)
        builder.add_cylinder_visual(radius=self.BUTTON_RADIUS, half_length=0.01,
            material=sapien.render.RenderMaterial(base_color=color))
        builder.initial_pose = sapien.Pose(p=[0, 0, 0.01])
        return builder.build_kinematic(name=name)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        # Build one button per color
        self.buttons = []
        for i, (color, name) in enumerate(LIGHT_COLORS):
            btn = self._build_button(color, f"button_{name}")
            self.buttons.append(btn)


    def _show_color(self, color_idx):
        """Show only the button with the given color, hide all others."""
        b = self.num_envs
        visible_pos = torch.zeros((b, 3), device=self.device)
        visible_pos[..., 0] = -0.05; visible_pos[..., 2] = 0.01
        hidden_pos = torch.zeros((b, 3), device=self.device)
        hidden_pos[..., 2] = -1

        for i, btn in enumerate(self.buttons):
            if i == color_idx:
                btn.set_pose(Pose.create_from_pq(p=visible_pos, q=[1, 0, 0, 0]))
            else:
                btn.set_pose(Pose.create_from_pq(p=hidden_pos, q=[1, 0, 0, 0]))
        self._current_color_idx = color_idx

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._step_count = 0
            self._pressed_correct = False
            self._pressed_wrong = False
            self._next_color_change = np.random.randint(50, 100)

            # Randomly select target color each episode
            self._target_color_idx = np.random.randint(0, len(LIGHT_COLORS))

            # Start with a random non-target color
            start_colors = [i for i in range(len(LIGHT_COLORS)) if i != self._target_color_idx]
            self._show_color(start_colors[np.random.randint(0, len(start_colors))])
            target_color_name = LIGHT_COLORS[self._target_color_idx][1]
            self.task_instruction = f"Press the button only when it turns {target_color_name}."

    def _get_button_pos(self):
        return self.buttons[self._current_color_idx].pose.p

    def step(self, action):
        self._step_count += 1

        # Change color periodically
        if self._step_count >= self._next_color_change:
            new_color = np.random.randint(0, len(LIGHT_COLORS))
            self._show_color(new_color)
            self._next_color_change = self._step_count + np.random.randint(20, 51)

        obs, reward, terminated, truncated, info = super().step(action)

        # Check press
        if not self._pressed_correct and not self._pressed_wrong:
            tcp_pos = self.agent.tcp.pose.p
            btn_pos = self._get_button_pos()
            dist = torch.linalg.norm(tcp_pos - btn_pos, axis=1)
            if (dist < self.PRESS_DISTANCE).any():
                if self._current_color_idx == self._target_color_idx:
                    self._pressed_correct = True
                else:
                    self._pressed_wrong = True

        return obs, reward, terminated, truncated, info

    def evaluate(self):
        success = torch.tensor([self._pressed_correct], device=self.device)
        failed = torch.tensor([self._pressed_wrong], device=self.device)
        is_target_color = torch.tensor([self._current_color_idx == self._target_color_idx], device=self.device)
        return {"success": success, "failed": failed, "is_target_color": is_target_color}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose,
                   is_target_color=info["is_target_color"])
        if "state" in self.obs_mode:
            obs.update(button_pos=self._get_button_pos())
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        tcp_pos = self.agent.tcp.pose.p
        btn_pos = self._get_button_pos()
        dist = torch.linalg.norm(tcp_pos - btn_pos, axis=1)
        reward = 1 - torch.tanh(5 * dist)
        if self._current_color_idx == self._target_color_idx:
            reward += 1.0  # approach bonus when correct color
        reward[info["success"]] = 5.0
        reward[info["failed"]] = -3.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0
