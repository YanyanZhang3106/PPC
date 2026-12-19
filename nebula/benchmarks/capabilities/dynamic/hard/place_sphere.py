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


@register_env("Dynamic-PlaceSphere-Hard", max_episode_steps=200)
class DynamicPlaceSphereHardEnv(BaseEnv):
    """
    **Task Description:**
    Place the sphere into a bin whose position suddenly changes (teleports) during the task.
    The bin stays still for a while, then jumps to a new position at a random step.
    The robot must detect the change and re-plan placement.

    **Randomizations:**
    - Teleport step randomized (between step 30-80).
    - New bin position randomized within reachable area.

    **Success Conditions:**
    - Sphere is on top of the bin at its CURRENT position, static, and not grasped.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    radius = 0.02
    inner_side_half_len = 0.04
    short_side_half_size = 0.005
    block_half_size = [0.005, 0.045, 0.045]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._step_count = 0
        self._teleport_step = 50
        self._teleported = False
        self._new_bin_pos = None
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

    def _build_bin(self):
        builder = self.scene.create_actor_builder()
        dx = self.block_half_size[1] - self.block_half_size[0]
        dy = self.block_half_size[1] - self.block_half_size[0]
        dz = self.short_side_half_size + self.block_half_size[0]
        edge_hs = [self.short_side_half_size, self.block_half_size[1], self.short_side_half_size]
        poses = [
            sapien.Pose([0, 0, 0]),
            sapien.Pose([-dx, 0, dz]), sapien.Pose([dx, 0, dz]),
            sapien.Pose([0, -dy, dz]), sapien.Pose([0, dy, dz]),
        ]
        half_sizes = [
            [self.block_half_size[1], self.block_half_size[2], self.block_half_size[0]],
            edge_hs, edge_hs,
            [self.block_half_size[1], self.short_side_half_size, self.short_side_half_size],
            [self.block_half_size[1], self.short_side_half_size, self.short_side_half_size],
        ]
        for pose, hs in zip(poses, half_sizes):
            builder.add_box_collision(pose, hs)
            builder.add_box_visual(pose, hs)
        builder.initial_pose = sapien.Pose(p=[0, 0, 0])
        return builder.build_kinematic(name="bin")

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        self.obj = actors.build_sphere(
            self.scene, radius=self.radius,
            color=np.array([12, 42, 160, 255]) / 255,
            name="sphere", body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.radius], q=[1, 0, 0, 0]))

        self.bin = self._build_bin()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._step_count = 0
            self._teleported = False
            self._teleport_step = np.random.randint(30, 81)

            # Pre-compute new bin position after teleport
            self._new_bin_pos = np.array([
                np.random.uniform(-0.1, 0.1),
                np.random.uniform(-0.1, 0.1),
                self.block_half_size[0]
            ])

            s_xyz = torch.zeros((b, 3))
            s_xyz[..., 0] = -0.1; s_xyz[..., 2] = self.radius
            self.obj.set_pose(Pose.create_from_pq(p=s_xyz, q=[1, 0, 0, 0]))

            b_xyz = torch.zeros((b, 3))
            b_xyz[..., 0] = 0.05; b_xyz[..., 2] = self.block_half_size[0]
            self.bin.set_pose(Pose.create_from_pq(p=b_xyz, q=[1, 0, 0, 0]))

    def step(self, action):
        self._step_count += 1
        # Teleport bin at the designated step
        if self._step_count == self._teleport_step and not self._teleported:
            self._teleported = True
            b = self.num_envs
            new_pos = torch.tensor(self._new_bin_pos, device=self.device).unsqueeze(0).expand(b, -1)
            self.bin.set_pose(Pose.create_from_pq(p=new_pos, q=[1, 0, 0, 0]))
        return super().step(action)

    def evaluate(self):
        pos_obj = self.obj.pose.p
        pos_bin = self.bin.pose.p
        offset = pos_obj - pos_bin
        xy_flag = torch.linalg.norm(offset[..., :2], axis=1) <= self.inner_side_half_len
        z_flag = torch.abs(offset[..., 2] - self.radius - self.block_half_size[0]) <= 0.015
        is_on_bin = xy_flag & z_flag
        is_static = self.obj.is_static(lin_thresh=2e-2, ang_thresh=1.0)
        is_grasped = self.agent.is_grasping(self.obj)
        success = is_on_bin & is_static & (~is_grasped)
        return {"success": success, "is_on_bin": is_on_bin, "is_grasped": is_grasped}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose, is_grasped=info["is_grasped"])
        if "state" in self.obs_mode:
            obs.update(obj_pose=self.obj.pose.raw_pose, bin_pos=self.bin.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        tcp_pos = self.agent.tcp.pose.p
        obj_pos = self.obj.pose.p
        dist = torch.linalg.norm(tcp_pos - obj_pos, axis=1)
        reward = 2 * (1 - torch.tanh(5 * dist))
        reward[info["is_grasped"]] = 4.0
        bin_dist = torch.linalg.norm(obj_pos[..., :2] - self.bin.pose.p[..., :2], axis=1)
        place_reward = 1 - torch.tanh(5 * bin_dist)
        reward[info["is_grasped"]] += place_reward[info["is_grasped"]]
        reward[info["success"]] = 8.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8.0
