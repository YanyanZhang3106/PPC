"""
MoveBench: Pick Accelerating Cube environment for xArm6.

A cube moves with a random acceleration on the table.
The robot must track, approach, grasp, and lift the cube
despite its changing velocity.

Supports configurable initial speed and acceleration ranges.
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


@register_env("MoveBench-PickAcceleratingCube-v0", max_episode_steps=200)
class PickAcceleratingCubeXArm6Env(BaseEnv):
    """
    **Task Description:**
    Pick up a cube that moves with a random acceleration on the table.
    Unlike the constant-speed variant, the cube's velocity changes over
    time due to a per-episode random acceleration vector, making tracking
    and interception more challenging.

    **Randomizations:**
    - Initial cube position on table
    - Initial movement direction and speed
    - Acceleration magnitude and direction (2D, on table plane)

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
        cube_speed_min=0.02,     # v₀ ∈ [2, 3] cm/s (shared across Easy/Medium/Hard bins)
        cube_speed_max=0.03,
        cube_accel_min=0.03,     # Medium default: a ∈ [3, 5] cm/s²
        cube_accel_max=0.05,
        cube_half_size=0.02,
        lift_height=0.03,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.cube_speed_min = cube_speed_min
        self.cube_speed_max = cube_speed_max
        self.cube_accel_min = cube_accel_min
        self.cube_accel_max = cube_accel_max
        self.cube_half_size = cube_half_size
        self.lift_height = lift_height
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
            name="accelerating_cube",
            initial_pose=sapien.Pose(p=[0, 0, 0.5]),
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Random initial cube position within robot reach
            cube_xyz = torch.zeros((b, 3), device=self.device)
            cube_xyz[:, 0] = torch.rand((b,), device=self.device) * 0.2 + 0.0   # [0.0, 0.2]
            cube_xyz[:, 1] = torch.rand((b,), device=self.device) * 0.2 - 0.1   # [-0.1, 0.1]
            cube_xyz[:, 2] = self.cube_half_size

            self.cube.set_pose(Pose.create_from_pq(p=cube_xyz))

            # Random initial movement direction and speed
            direction = torch.randn((b, 2), device=self.device)
            direction = direction / (torch.linalg.norm(direction, dim=1, keepdim=True) + 1e-8)

            speed = (
                torch.rand((b, 1), device=self.device)
                * (self.cube_speed_max - self.cube_speed_min)
                + self.cube_speed_min
            )

            self._cube_velocity = torch.zeros((b, 3), device=self.device)
            self._cube_velocity[:, :2] = direction * speed

            # Acceleration along the same movement direction (no direction change)
            accel_mag = (
                torch.rand((b, 1), device=self.device)
                * (self.cube_accel_max - self.cube_accel_min)
                + self.cube_accel_min
            )

            self._cube_acceleration = torch.zeros((b, 3), device=self.device)
            self._cube_acceleration[:, :2] = direction * accel_mag

            self._cube_initial_pos = cube_xyz.clone()
            self._is_grasped_flag = torch.zeros(b, dtype=torch.bool, device=self.device)


    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        is_grasped = self.agent.is_grasping(self.cube)
        self._is_grasped_flag = is_grasped

        if not is_grasped.all():
            not_grasped = ~is_grasped
            dt = self.control_timestep
            cube_pos = self.cube.pose.p.clone()

            # Update velocity with acceleration
            self._cube_velocity[not_grasped] = (
                self._cube_velocity[not_grasped]
                + self._cube_acceleration[not_grasped] * dt
            )

            # Move cube with updated velocity
            new_pos = cube_pos.clone()
            new_pos[not_grasped] = cube_pos[not_grasped] + self._cube_velocity[not_grasped] * dt

            # Keep z on table surface when not grasped
            new_pos[not_grasped, 2] = self.cube_half_size

            # Preserve current orientation (important for non-upright objects)
            self.cube.set_pose(Pose.create_from_pq(p=new_pos, q=self.cube.pose.q))
            self.cube.set_linear_velocity(self._cube_velocity)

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
            cube_acceleration=self._cube_acceleration,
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
