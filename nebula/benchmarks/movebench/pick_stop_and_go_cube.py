"""
MoveBench: Pick Stop-and-Go Cube environment for xArm6.

A cube moves in a straight line but alternates between moving and
pausing at random intervals. The robot must exploit pause windows
to approach and grasp the cube.

Supports configurable speed, move duration, and pause duration ranges.
"""

from typing import Any, Dict, Union

import numpy as np
import sapien
import torch

from nebula.core.embodiment.robots import XArm6WithGripper
from nebula.core.simulation.engine import BaseEnv
from nebula.core.sensors.camera import CameraConfig
from nebula.utils import sapien_utils
from nebula.utils.building import actors
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs.pose import Pose
from nebula.utils.structs.types import GPUMemoryConfig, SimConfig


@register_env("MoveBench-PickStopAndGoCube-v0", max_episode_steps=200)
class PickStopAndGoCubeXArm6Env(BaseEnv):
    """
    **Task Description:**
    Pick up a cube that moves in a straight line but randomly alternates
    between moving and pausing. The cube moves for a random number of
    steps, then stops for a random number of steps, then moves again,
    and so on.

    **Randomizations:**
    - Initial cube position on table
    - Movement direction (fixed for the episode)
    - Move duration per interval (move_steps_min to move_steps_max)
    - Pause duration per interval (pause_steps_min to pause_steps_max)

    **Success Conditions:**
    - Robot grasps the cube
    - Cube is lifted at least 3cm above the table
    """

    SUPPORTED_ROBOTS = ["xarm6_with_gripper"]
    agent: XArm6WithGripper

    def __init__(
        self,
        *args,
        robot_uids="xarm6_with_gripper",
        robot_init_qpos_noise=0.02,
        cube_half_size=0.02,
        lift_height=0.03,
        cube_speed=0.07,                     # 7 cm/s
        move_steps_min=3,                    # 3-7 steps (0.15-0.35s @ 20Hz)
        move_steps_max=7,                    # ensures multiple go/stop cycles per episode
        pause_steps_min=3,                   # 3-6 steps (0.15-0.3s)
        pause_steps_max=6,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.cube_half_size = cube_half_size
        self.lift_height = lift_height
        self.cube_speed = cube_speed
        self.move_steps_min = move_steps_min
        self.move_steps_max = move_steps_max
        self.pause_steps_min = pause_steps_min
        self.pause_steps_max = pause_steps_max
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**25, max_rigid_patch_count=2**18
            )
        )

    @property
    def _default_sensor_configs(self):
        base_pose = sapien_utils.look_at(eye=[0.3, 0, 0.2], target=[-0.1, 0, 0])
        base_camera = CameraConfig(
            "base_camera",
            pose=base_pose,
            width=512,
            height=512,
            fov=np.pi / 2,
            near=0.01,
            far=100,
        )

        hand_camera = CameraConfig(
            uid="hand_camera",
            pose=sapien.Pose(p=[0, 0, -0.05], q=[0, 0.7071, 0, 0.7071]),
            width=512,
            height=512,
            fov=np.pi / 2,
            near=0.01,
            far=100,
            mount=self.agent.tcp,
        )

        return [base_camera, hand_camera]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        self.cube = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=[0.8, 0.2, 0.2, 1],  # Red cube
            name="stop_and_go_cube",
            initial_pose=sapien.Pose(p=[0, 0, 0.5]),
        )

    def _schedule_next_phase(self, b: int):
        """Schedule the next move or pause phase for each env."""
        # Toggle phase: moving <-> paused
        self._is_moving = ~self._is_moving

        # Sample duration for the new phase
        if self._is_moving.any():
            n_moving = self._is_moving.sum().item()
            self._phase_remaining[self._is_moving] = torch.randint(
                self.move_steps_min, self.move_steps_max + 1,
                (n_moving,), device=self.device,
            )
        if (~self._is_moving).any():
            n_paused = (~self._is_moving).sum().item()
            self._phase_remaining[~self._is_moving] = torch.randint(
                self.pause_steps_min, self.pause_steps_max + 1,
                (n_paused,), device=self.device,
            )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Random initial cube position
            cube_xyz = torch.zeros((b, 3), device=self.device)
            cube_xyz[:, 0] = torch.rand((b,), device=self.device) * 0.2 + 0.0   # [0.0, 0.2]
            cube_xyz[:, 1] = torch.rand((b,), device=self.device) * 0.2 - 0.1   # [-0.1, 0.1]
            cube_xyz[:, 2] = self.cube_half_size
            self.cube.set_pose(Pose.create_from_pq(p=cube_xyz))

            # Fixed movement direction for the episode
            direction = torch.randn((b, 2), device=self.device)
            direction = direction / (torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-8)
            self._cube_velocity = torch.zeros((b, 3), device=self.device)
            self._cube_velocity[:, :2] = direction * self.cube_speed

            # Start in moving phase
            self._is_moving = torch.ones(b, dtype=torch.bool, device=self.device)
            self._phase_remaining = torch.randint(
                self.move_steps_min, self.move_steps_max + 1,
                (b,), device=self.device,
            )

            self._is_grasped_flag = torch.zeros(b, dtype=torch.bool, device=self.device)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        is_grasped = self.agent.is_grasping(self.cube)
        self._is_grasped_flag = is_grasped

        if not is_grasped.all():
            not_grasped = ~is_grasped
            dt = self.control_timestep
            cube_pos = self.cube.pose.p.clone()

            # Only move envs that are in "moving" phase and not grasped
            should_move = self._is_moving & not_grasped
            new_pos = cube_pos.clone()
            new_pos[should_move] = cube_pos[should_move] + self._cube_velocity[should_move] * dt

            # Keep z on table surface when not grasped
            new_pos[not_grasped, 2] = self.cube_half_size

            # Preserve current orientation (important for non-upright objects)
            self.cube.set_pose(Pose.create_from_pq(p=new_pos, q=self.cube.pose.q))
            # Set velocity to zero for paused envs
            vel = self._cube_velocity.clone()
            vel[~self._is_moving] = 0
            self.cube.set_linear_velocity(vel)

            # Tick phase countdown and switch phases when expired
            self._phase_remaining -= 1
            expired = self._phase_remaining <= 0
            if expired.any():
                self._schedule_next_phase(expired.sum().item())

        return obs, reward, terminated, truncated, info

    def evaluate(self):
        cube_pos = self.cube.pose.p
        is_grasped = self.agent.is_grasping(self.cube)
        is_lifted = cube_pos[:, 2] > (self.cube_half_size + self.lift_height)
        success = is_grasped & is_lifted

        return {
            "success": success,
            "is_grasped": is_grasped,
            "is_lifted": is_lifted,
        }

    def _get_obs_extra(self, info: Dict):
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            cube_pose=self.cube.pose.raw_pose,
            tcp_to_cube_pos=self.cube.pose.p - self.agent.tcp.pose.p,
            is_grasping=self.agent.is_grasping(self.cube),
            cube_velocity=self._cube_velocity,
        )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        reward = torch.zeros(self.num_envs, device=self.device)

        cube_pos = self.cube.pose.p
        tcp_pos = self.agent.tcp.pose.p

        # 1. Reaching reward
        tcp_to_cube_dist = torch.linalg.norm(cube_pos - tcp_pos, dim=1)
        reaching_reward = 1.0 - torch.tanh(5.0 * tcp_to_cube_dist)
        reward += reaching_reward

        # 2. Grasping reward
        is_grasping = self.agent.is_grasping(self.cube).float()
        reward += is_grasping * 3.0

        # 3. Lifting reward
        lift_progress = (cube_pos[:, 2] - self.cube_half_size) / self.lift_height
        lift_progress = torch.clamp(lift_progress, 0, 1)
        reward += lift_progress * 3.0 * is_grasping

        # 4. Success bonus
        if "success" in info:
            reward += info["success"].float() * 10.0

        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        return torch.clamp(self.compute_dense_reward(obs, action, info) / 17.0, 0.0, 1.0)
