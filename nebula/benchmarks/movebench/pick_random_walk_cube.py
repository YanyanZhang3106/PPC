"""
MoveBench: Pick Random Walk Cube environment for xArm6.

A cube performs a random walk on the table, periodically changing
its movement direction. The robot must track and intercept the
unpredictably wandering cube, grasp it, and lift it.

Supports configurable speed and direction-change interval.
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


# xArm6 reachable workspace on the table (conservative bounds)
REACHABLE_X_MIN = 0.0
REACHABLE_X_MAX = 0.2
REACHABLE_Y_MIN = -0.1
REACHABLE_Y_MAX = 0.1


@register_env("MoveBench-PickRandomWalkCube-v0", max_episode_steps=200)
class PickRandomWalkCubeXArm6Env(BaseEnv):
    """
    **Task Description:**
    Pick up a cube that performs a random walk on the table. The cube
    moves at a slow constant speed but randomly changes direction at
    irregular intervals, making its trajectory unpredictable.

    **Randomizations:**
    - Initial cube position on table (within reachable area)
    - Initial movement direction
    - Direction change interval (steps between turns)
    - New direction at each turn (uniformly random)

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
        cube_speed=0.05,                     # 5 cm/s
        direction_change_interval_min=5,     # 5-12 steps (0.25-0.6s @ 20Hz)
        direction_change_interval_max=12,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.cube_half_size = cube_half_size
        self.lift_height = lift_height
        self.cube_speed = cube_speed
        self.direction_change_interval_min = direction_change_interval_min
        self.direction_change_interval_max = direction_change_interval_max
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
            name="random_walk_cube",
            initial_pose=sapien.Pose(p=[0, 0, 0.5]),
        )

    def _random_direction(self, b: int) -> torch.Tensor:
        """Sample uniformly random 2D unit directions."""
        angle = torch.rand(b, device=self.device) * (2 * np.pi)
        direction = torch.zeros((b, 3), device=self.device)
        direction[:, 0] = torch.cos(angle)
        direction[:, 1] = torch.sin(angle)
        return direction

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Random initial cube position within reachable area
            cube_xyz = torch.zeros((b, 3), device=self.device)
            cube_xyz[:, 0] = torch.rand(b, device=self.device) * (REACHABLE_X_MAX - REACHABLE_X_MIN) + REACHABLE_X_MIN
            cube_xyz[:, 1] = torch.rand(b, device=self.device) * (REACHABLE_Y_MAX - REACHABLE_Y_MIN) + REACHABLE_Y_MIN
            cube_xyz[:, 2] = self.cube_half_size
            self.cube.set_pose(Pose.create_from_pq(p=cube_xyz))

            # Initial random direction
            self._cube_velocity = self._random_direction(b) * self.cube_speed

            # Schedule first direction change
            self._step_count = 0
            self._next_change_step = torch.randint(
                self.direction_change_interval_min,
                self.direction_change_interval_max + 1,
                (b,),
                device=self.device,
            )
            self._is_grasped_flag = torch.zeros(b, dtype=torch.bool, device=self.device)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        self._step_count += 1
        is_grasped = self.agent.is_grasping(self.cube)
        self._is_grasped_flag = is_grasped

        if not is_grasped.all():
            not_grasped = ~is_grasped

            # Check which envs need a direction change
            needs_change = not_grasped & (self._step_count >= self._next_change_step)
            if needs_change.any():
                n = needs_change.sum().item()
                self._cube_velocity[needs_change] = self._random_direction(n)[:n] * self.cube_speed
                # Schedule next direction change
                self._next_change_step[needs_change] = self._step_count + torch.randint(
                    self.direction_change_interval_min,
                    self.direction_change_interval_max + 1,
                    (n,),
                    device=self.device,
                )

            dt = self.control_timestep
            cube_pos = self.cube.pose.p.clone()

            # Move cube
            new_pos = cube_pos.clone()
            new_pos[not_grasped] = cube_pos[not_grasped] + self._cube_velocity[not_grasped] * dt

            # Bounce off reachable workspace edges
            for dim, (lo, hi) in enumerate([
                (REACHABLE_X_MIN, REACHABLE_X_MAX),
                (REACHABLE_Y_MIN, REACHABLE_Y_MAX),
            ]):
                out_lo = new_pos[:, dim] < lo
                out_hi = new_pos[:, dim] > hi
                self._cube_velocity[out_lo, dim] = self._cube_velocity[out_lo, dim].abs()
                self._cube_velocity[out_hi, dim] = -self._cube_velocity[out_hi, dim].abs()
                new_pos[:, dim] = new_pos[:, dim].clamp(lo, hi)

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
