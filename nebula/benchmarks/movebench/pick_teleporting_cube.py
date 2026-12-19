"""
MoveBench: Pick Teleporting Cube environment for xArm6.

A cube suddenly teleports to a new position at a random time step.
The robot must detect the displacement, re-approach, grasp, and lift
the cube. The teleport destination is always within robot reach.

Supports configurable number of teleports and timing range.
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


@register_env("MoveBench-PickTeleportingCube-v0", max_episode_steps=200)
class PickTeleportingCubeXArm6Env(BaseEnv):
    """
    **Task Description:**
    Pick up a cube that suddenly teleports to a new position at random
    time steps during the episode. The robot must adapt to the sudden
    displacement and successfully grasp and lift the cube.

    **Randomizations:**
    - Initial cube position on table (within reachable area)
    - Teleport timing (uniformly sampled within [teleport_step_min, teleport_step_max])
    - Teleport destination (random position within reachable area,
      at least min_teleport_dist away from current position)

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
        teleport_step_min=3,                 # first teleport early in the episode
        teleport_step_max=10,                # ensures teleport happens before any grasp attempt
        min_teleport_dist=0.08,
        n_teleports=2,                       # 2 teleports per episode
        teleport_spacing_min=10,             # so the second teleport also happens within the episode
        teleport_spacing_max=20,
        **kwargs,
    ):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.cube_half_size = cube_half_size
        self.lift_height = lift_height
        self.teleport_step_min = teleport_step_min
        self.teleport_step_max = teleport_step_max
        self.min_teleport_dist = min_teleport_dist
        self.n_teleports = n_teleports
        self.teleport_spacing_min = teleport_spacing_min
        self.teleport_spacing_max = teleport_spacing_max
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
            name="teleporting_cube",
            initial_pose=sapien.Pose(p=[0, 0, 0.5]),
        )

    def _sample_reachable_pos(self, b: int) -> torch.Tensor:
        """Sample random positions within xArm6 reachable workspace."""
        xyz = torch.zeros((b, 3), device=self.device)
        xyz[:, 0] = torch.rand(b, device=self.device) * (REACHABLE_X_MAX - REACHABLE_X_MIN) + REACHABLE_X_MIN
        xyz[:, 1] = torch.rand(b, device=self.device) * (REACHABLE_Y_MAX - REACHABLE_Y_MIN) + REACHABLE_Y_MIN
        xyz[:, 2] = self.cube_half_size
        return xyz

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # Random initial cube position
            cube_xyz = self._sample_reachable_pos(b)
            self.cube.set_pose(Pose.create_from_pq(p=cube_xyz))

            # Schedule N teleports: first in [teleport_step_min, teleport_step_max],
            # subsequent ones spaced by [teleport_spacing_min, teleport_spacing_max]
            self._step_count = 0
            self._teleport_schedule = []
            t = int(np.random.randint(self.teleport_step_min, self.teleport_step_max + 1))
            for _ in range(int(self.n_teleports)):
                self._teleport_schedule.append(t)
                t += int(np.random.randint(self.teleport_spacing_min, self.teleport_spacing_max + 1))
            self._teleport_idx = 0
            self._is_grasped_flag = torch.zeros(b, dtype=torch.bool, device=self.device)

    def _teleport_cube(self):
        """Teleport cube to a new reachable position, at least min_teleport_dist away."""
        b = self.num_envs
        cur_pos = self.cube.pose.p.clone()

        # Rejection-sample a new position that is far enough from current
        new_pos = self._sample_reachable_pos(b)
        for _ in range(20):  # retry up to 20 times for distance constraint
            dist = torch.linalg.norm(new_pos[:, :2] - cur_pos[:, :2], dim=1)
            too_close = dist < self.min_teleport_dist
            if not too_close.any():
                break
            n_resample = too_close.sum().item()
            new_pos[too_close] = self._sample_reachable_pos(n_resample)[: n_resample]

        # Preserve current orientation (important for non-upright objects)
        self.cube.set_pose(Pose.create_from_pq(p=new_pos, q=self.cube.pose.q))
        # Zero out velocity after teleport
        self.cube.set_linear_velocity(torch.zeros((b, 3), device=self.device))

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        self._step_count += 1
        is_grasped = self.agent.is_grasping(self.cube)
        self._is_grasped_flag = is_grasped

        # Fire any pending teleports whose step has passed and cube not grasped
        while (
            self._teleport_idx < len(self._teleport_schedule)
            and self._step_count >= self._teleport_schedule[self._teleport_idx]
            and not is_grasped.all()
        ):
            self._teleport_cube()
            self._teleport_idx += 1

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
