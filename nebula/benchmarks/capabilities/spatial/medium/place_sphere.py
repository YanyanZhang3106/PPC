from typing import Any, Dict, Union

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import sapien
import torch
import torch.random
from transforms3d.euler import euler2quat
from scipy.spatial.transform import Rotation as R

from nebula.core.embodiment.robots import Fetch, Panda
from nebula.core.simulation.engine import BaseEnv
from nebula.core.simulation.utils import randomization
from nebula.core.sensors.camera import CameraConfig
from nebula.utils import common, sapien_utils
from nebula.utils.building import actors
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs import Pose
from nebula.utils.structs.types import Array, GPUMemoryConfig, SimConfig


@register_env("Spatial-PlaceSphere-Medium", max_episode_steps=50)
class SpatialPlaceSphereMediumEnv(BaseEnv):
    """
    **Task Description:**
    Place the blue sphere into the target bin according to a randomly assigned command (upper or lower).
    There are two bins: one on top of a cuboid (upper) and one on the table (lower).

    **Randomizations:**
    - The cuboid position is randomized in [0, 0.1] x [-0.1, 0.1]
    - The bin on top of the cuboid is positioned directly above the cuboid
    - The bin on the table is placed close to the cuboid (on the left or right side)
    - The sphere is initialized at a fixed position (x=-0.075, y=0.0)
    - Each episode, the target bin is randomly chosen: "upper" (on cuboid) or "lower" (on table)

    **Success Conditions:**
    - The sphere is placed on the target bin (upper or lower based on the random command).
    - The robot remains static and the gripper is not closed at the end state.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]

    # Specify some supported robot types
    agent: Union[Panda, Fetch]

    # set some commonly used values
    radius = 0.02  # radius of the sphere
    inner_side_half_len = 1.5 * radius  # side length of the bin's inner square (1.5 times the sphere radius)
    short_side_half_size = 0.0025  # length of the shortest edge of the block
    # Cuboid dimensions
    cuboid_half_size = [0.03, 0.03, 0.05]  # [x, y, z] half sizes for the cuboid
    block_half_size = [
        short_side_half_size,
        2 * short_side_half_size + inner_side_half_len,
        2 * short_side_half_size + inner_side_half_len,
    ]  # The bottom block of the bin, which is larger: The list represents the half length of the block along the [x, y, z] axis respectively.
    edge_block_half_size = [
        short_side_half_size,
        2 * short_side_half_size + inner_side_half_len,
        2 * short_side_half_size,
    ]  # The edge block of the bin, which is smaller. The representations are similar to the above one

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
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
        # Base camera configuration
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
        
        # Hand camera configuration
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

        # Back right camera
        back_right_pose = sapien_utils.look_at(eye=[-0.3, -0.3, 0.3], target=[0, 0, 0.1])
        back_right_camera = CameraConfig(
            uid="back_right_camera",
            pose=back_right_pose,
            width=512,
            height=512,
            fov=np.pi / 3,
            near=0.01,
            far=2.0,
        )

        # Back left camera
        back_left_pose = sapien_utils.look_at(eye=[-0.3, 0.3, 0.3], target=[0, 0, 0.1])
        back_left_camera = CameraConfig(
            uid="back_left_camera",
            pose=back_left_pose,
            width=512,
            height=512,
            fov=np.pi / 3,
            near=0.01,
            far=2.0,
        )

        # Front right camera
        front_right_pose = sapien_utils.look_at(eye=[0.5, -0.5, 0.3], target=[0, 0, 0.1])
        front_right_camera = CameraConfig(
            uid="front_right_camera",
            pose=front_right_pose,
            width=512,
            height=512,
            fov=np.pi / 3,
            near=0.01,
            far=2.0,
        )

        # Front left camera
        front_left_pose = sapien_utils.look_at(eye=[0.5, 0.5, 0.3], target=[0, 0, 0.1])
        front_left_camera = CameraConfig(
            uid="front_left_camera",
            pose=front_left_pose,
            width=512,
            height=512,
            fov=np.pi / 3,
            near=0.01,
            far=2.0,
        )
        
        return [base_camera, hand_camera, back_right_camera, back_left_camera, front_right_camera, front_left_camera]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, -0.2, 0.2], [0.0, 0.0, 0.2])
        return CameraConfig(
            "render_camera", pose=pose, width=512, height=512, fov=1, near=0.01, far=100
        )

    def _build_bin(self, radius, name="bin"):
        builder = self.scene.create_actor_builder()
        builder.initial_pose = sapien.Pose(p=[0, 0, self.block_half_size[0]])

        # init the locations of the basic blocks
        dx = self.block_half_size[1] - self.block_half_size[0]
        dy = self.block_half_size[1] - self.block_half_size[0]
        dz = self.edge_block_half_size[2] + self.block_half_size[0]

        # build the bin bottom and edge blocks
        poses = [
            sapien.Pose([0, 0, 0]),
            sapien.Pose([-dx, 0, dz]),
            sapien.Pose([dx, 0, dz]),
            sapien.Pose([0, -dy, dz]),
            sapien.Pose([0, dy, dz]),
        ]
        half_sizes = [
            [self.block_half_size[1], self.block_half_size[2], self.block_half_size[0]],
            self.edge_block_half_size,
            self.edge_block_half_size,
            [
                self.edge_block_half_size[1],
                self.edge_block_half_size[0],
                self.edge_block_half_size[2],
            ],
            [
                self.edge_block_half_size[1],
                self.edge_block_half_size[0],
                self.edge_block_half_size[2],
            ],
        ]
        for pose, half_size in zip(poses, half_sizes):
            builder.add_box_collision(pose, half_size)
            builder.add_box_visual(pose, half_size)

        # build the kinematic bin
        return builder.build_kinematic(name=name)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))


    def _load_scene(self, options: dict):
        # load the table
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        # load the sphere
        self.obj = actors.build_sphere(
            self.scene,
            radius=self.radius,
            color=np.array([12, 42, 160, 255]) / 255,
            name="sphere",
            body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.radius], q=[1, 0, 0, 0]),
        )

        # load the cuboid (static, as a platform)
        self.cuboid = actors.build_box(
            self.scene,
            half_sizes=self.cuboid_half_size,
            color=np.array([0.7, 0.7, 0.7, 1.0]),  # gray color
            name="cuboid",
            body_type="static",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.cuboid_half_size[2]], q=[1, 0, 0, 0]),
        )

        # load the bin on top of cuboid
        self.bin_on_cuboid = self._build_bin(self.radius, name="bin_on_cuboid")
        self.bin_on_cuboid.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))
        
        # load the bin on table (exact same as bin_on_cuboid)
        self.bin_on_table = self._build_bin(self.radius, name="bin_on_table")
        self.bin_on_table.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            # init the table scene
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            # init the sphere at a fixed position in the first 1/4 zone along the x-axis
            xyz = torch.zeros((b, 3))
            xyz[..., 0] = -0.075  # fixed x position in first 1/4 zone (middle of [-0.1, -0.05])
            xyz[..., 1] = 0.0     # fixed y position (center)
            xyz[..., 2] = self.radius  # on the table
            q = [1, 0, 0, 0]
            obj_pose = Pose.create_from_pq(p=xyz, q=q)
            self.obj.set_pose(obj_pose)

            # Position the cuboid in the last 1/2 zone along the x-axis
            cuboid_pos = torch.zeros((b, 3))
            cuboid_pos[:, 0] = torch.rand((b, 1))[..., 0] * 0.1  # x in [0, 0.1]
            cuboid_pos[:, 1] = torch.rand((b, 1))[..., 0] * 0.2 - 0.1  # y in [-0.1, 0.1]
            cuboid_pos[:, 2] = self.cuboid_half_size[2]  # on the table
            cuboid_pose = Pose.create_from_pq(p=cuboid_pos, q=q)
            self.cuboid.set_pose(cuboid_pose)

            # Position the bin on top of the cuboid
            bin_on_cuboid_pos = cuboid_pos.clone()
            bin_on_cuboid_pos[:, 2] = (
                self.cuboid_half_size[2] * 2 + self.block_half_size[0]
            )  # on top of cuboid
            bin_on_cuboid_pose = Pose.create_from_pq(p=bin_on_cuboid_pos, q=q)
            self.bin_on_cuboid.set_pose(bin_on_cuboid_pose)

            # Position the bin on table, close to the cuboid
            bin_on_table_pos = cuboid_pos.clone()
            # Place it next to the cuboid (offset by cuboid size + small gap)
            offset_distance = self.cuboid_half_size[0] + 0.05  # 5cm gap
            # Randomly choose left or right side for each environment
            side = (torch.rand((b,)) > 0.5).float() * 2 - 1  # -1 or 1, shape [b]
            bin_on_table_pos[:, 1] = bin_on_table_pos[:, 1] + side * offset_distance
            bin_on_table_pos[:, 2] = self.block_half_size[0]  # on the table
            bin_on_table_pose = Pose.create_from_pq(p=bin_on_table_pos, q=q)
            self.bin_on_table.set_pose(bin_on_table_pose)
            
            # Randomly choose target bin: "upper" (on cuboid) or "lower" (on table)
            self.target_bin_type = []  # "upper" or "lower"
            self.target_bin_list = []
            
            for i in range(b):
                # Use the environment's batched episode RNG for proper randomization
                env_rng = self._batched_episode_rng[i]
                # Randomly choose upper or lower
                is_upper = env_rng.rand() > 0.5
                if is_upper:
                    self.target_bin_type.append("upper")
                    self.target_bin_list.append(self.bin_on_cuboid)
                else:
                    self.target_bin_type.append("lower")
                    self.target_bin_list.append(self.bin_on_table)
            
            # For single environment, also store as simple attributes for compatibility
            if b == 1:
                self.target_bin_type = self.target_bin_type[0]
                self.target_bin = self.target_bin_list[0]

    def evaluate(self):
        pos_obj = self.obj.pose.p
        is_obj_grasped = self.agent.is_grasping(self.obj)
        b = len(pos_obj)
        
        # Check if sphere is on the target bin (upper or lower based on random choice)
        is_obj_on_target_bin = torch.zeros(b, dtype=torch.bool, device=self.device)
        
        # Check each environment's target bin
        for i in range(b):
            target_bin = self.target_bin_list[i]
            pos_bin = target_bin.pose.p[i:i+1]  # Get position for this environment
            offset = pos_obj[i:i+1] - pos_bin
            xy_flag = torch.linalg.norm(offset[..., :2], axis=1) <= 0.015
            z_flag = (
                torch.abs(offset[..., 2] - self.radius - self.block_half_size[0]) <= 0.015
            )
            is_obj_on_target_bin[i] = torch.logical_and(xy_flag, z_flag)[0]
        
        # Also check if sphere is on the non-target bin (should not be there)
        is_obj_on_non_target_bin = torch.zeros(b, dtype=torch.bool, device=self.device)
        for i in range(b):
            if self.target_bin_type == "upper":
                non_target_bin = self.bin_on_table
            else:
                non_target_bin = self.bin_on_cuboid
            pos_bin = non_target_bin.pose.p[i:i+1]
            offset = pos_obj[i:i+1] - pos_bin
            xy_flag = torch.linalg.norm(offset[..., :2], axis=1) <= 0.015
            z_flag = (
                torch.abs(offset[..., 2] - self.radius - self.block_half_size[0]) <= 0.015
            )
            is_obj_on_non_target_bin[i] = torch.logical_and(xy_flag, z_flag)[0]
        
        # Success only if on the target bin, not on the non-target bin
        success = is_obj_on_target_bin & (~is_obj_grasped) & (~is_obj_on_non_target_bin)
        
        return {
            "is_obj_grasped": is_obj_grasped,
            "is_obj_on_target_bin": is_obj_on_target_bin,
            "is_obj_on_non_target_bin": is_obj_on_non_target_bin,
            "target_bin_type": self.target_bin_type if b == 1 else self.target_bin_type,
            "success": success,
        }

    def _get_obs_extra(self, info: Dict):
        obs = dict(
            is_grasped=info["is_obj_grasped"],
            tcp_pose=self.agent.tcp.pose.raw_pose,
            bin_on_cuboid_pos=self.bin_on_cuboid.pose.p,
            bin_on_table_pos=self.bin_on_table.pose.p,
            cuboid_pos=self.cuboid.pose.p,
        )
        if "state" in self.obs_mode:
            obs.update(
                obj_pose=self.obj.pose.raw_pose,
                tcp_to_obj_pos=self.obj.pose.p - self.agent.tcp.pose.p,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        # reaching reward
        tcp_pose = self.agent.tcp.pose.p
        obj_pos = self.obj.pose.p
        obj_to_tcp_dist = torch.linalg.norm(tcp_pose - obj_pos, axis=1)
        reward = 2 * (1 - torch.tanh(5 * obj_to_tcp_dist))

        # grasp and place reward (use target bin based on random choice)
        obj_pos = self.obj.pose.p
        b = len(obj_pos)
        
        # Compute distance to each environment's target bin
        obj_to_bin_top_dist = torch.zeros(b, device=self.device)
        for i in range(b):
            target_bin = self.target_bin_list[i]
            bin_top_pos = target_bin.pose.p[i:i+1].clone()
            bin_top_pos[:, 2] = bin_top_pos[:, 2] + self.block_half_size[0] + self.radius
            dist = torch.linalg.norm(bin_top_pos - obj_pos[i:i+1], axis=1)
            obj_to_bin_top_dist[i] = dist[0]
        
        place_reward = 1 - torch.tanh(5.0 * obj_to_bin_top_dist)
        reward[info["is_obj_grasped"]] = (4 + place_reward)[info["is_obj_grasped"]]

        # ungrasp and static reward
        gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
        is_obj_grasped = info["is_obj_grasped"]
        ungrasp_reward = (
            torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / gripper_width
        )
        ungrasp_reward[
            ~is_obj_grasped
        ] = 16.0  # give ungrasp a bigger reward, so that it exceeds the robot static reward and the gripper can close
        v = torch.linalg.norm(self.obj.linear_velocity, axis=1)
        av = torch.linalg.norm(self.obj.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)
        robot_static_reward = self.agent.is_static(
            0.2
        )  # keep the robot static at the end state, since the sphere may spin when being placed on top
        reward[info["is_obj_on_target_bin"]] = (
            6 + (ungrasp_reward + static_reward + robot_static_reward) / 3.0
        )[info["is_obj_on_target_bin"]]

        # success reward
        reward[info["success"]] = 13
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        # this should be equal to compute_dense_reward / max possible reward
        max_reward = 13.0
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward