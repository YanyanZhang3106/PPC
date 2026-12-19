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


@register_env("Spatial-PlaceSphere-Easy", max_episode_steps=50)
class SpatialPlaceSphereEasyEnv(BaseEnv):
    """
    **Task Description:**
    Place the blue sphere into the target bin according to a randomly assigned order.

    **Randomizations:**
    - The sphere is initialized at a fixed position (x=-0.075, y=0.0).
    - Four identical bins are placed at left, right, front, and back of the sphere's initial position
      (0.15 units away from the sphere center in each direction).
    - Each episode, the four bins are randomly ordered, and the sphere must be placed in the first bin
      of this order (the target bin).

    **Success Conditions:**
    - The sphere is placed on the top of the target bin (first bin in the random order). 
    - The robot remains static and the gripper is not closed at the end state.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]

    # Specify some supported robot types
    agent: Union[Panda, Fetch]

    # set some commonly used values
    radius = 0.02  # radius of the sphere
    inner_side_half_len = 1.5 * radius  # side length of the bin's inner square (1.5 times the sphere radius)
    short_side_half_size = 0.0025  # length of the shortest edge of the block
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

        # load the four bins (left, right, front, back)
        self.bin_left = self._build_bin(self.radius, name="bin_left")
        self.bin_right = self._build_bin(self.radius, name="bin_right")
        self.bin_front = self._build_bin(self.radius, name="bin_front")
        self.bin_back = self._build_bin(self.radius, name="bin_back")
        
        # Set initial poses (will be updated in _initialize_episode)
        self.bin_left.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))
        self.bin_right.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))
        self.bin_front.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))
        self.bin_back.set_pose(Pose.create_from_pq(p=[0, 0, self.block_half_size[0]], q=[1, 0, 0, 0]))
        
        # Keep reference to all bins for compatibility
        self.bins = [self.bin_left, self.bin_right, self.bin_front, self.bin_back]
        
        # Create mapping from direction names to bin objects
        self.bin_dict = {
            "left": self.bin_left,
            "right": self.bin_right,
            "front": self.bin_front,
            "back": self.bin_back
        }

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

            # Place four bins at left, right, front, and back of the sphere's initial position
            bin_offset = 0.15  # distance from sphere center to bin center
            
            # Left bin (negative y direction)
            left_pos = xyz.clone()
            left_pos[:, 1] -= bin_offset  # move left (negative y)
            left_pos[:, 2] = self.block_half_size[0]  # on the table
            left_bin_pose = Pose.create_from_pq(p=left_pos, q=q)
            self.bin_left.set_pose(left_bin_pose)
            
            # Right bin (positive y direction)
            right_pos = xyz.clone()
            right_pos[:, 1] += bin_offset  # move right (positive y)
            right_pos[:, 2] = self.block_half_size[0]  # on the table
            right_bin_pose = Pose.create_from_pq(p=right_pos, q=q)
            self.bin_right.set_pose(right_bin_pose)
            
            # Front bin (positive x direction)
            front_pos = xyz.clone()
            front_pos[:, 0] += bin_offset  # move front (positive x)
            front_pos[:, 2] = self.block_half_size[0]  # on the table
            front_bin_pose = Pose.create_from_pq(p=front_pos, q=q)
            self.bin_front.set_pose(front_bin_pose)
            
            # Back bin (negative x direction)
            back_pos = xyz.clone()
            back_pos[:, 0] -= bin_offset  # move back (negative x)
            back_pos[:, 2] = self.block_half_size[0]  # on the table
            back_bin_pose = Pose.create_from_pq(p=back_pos, q=q)
            self.bin_back.set_pose(back_bin_pose)
            
            # Randomly assign order to bins each episode
            bin_directions = ["left", "right", "front", "back"]
            # Create random order for each environment
            # Generate different random permutation for each environment in the batch
            self.bin_order = []
            self.target_bin_name = []
            self.target_bin_list = []
            
            # Use the environment's batched episode RNG for proper randomization
            # This ensures each episode gets a different random order
            for i in range(b):
                # Get the RNG for this environment
                env_rng = self._batched_episode_rng[i]
                # Generate random permutation for this environment
                order_indices = env_rng.permutation(4)
                order = [bin_directions[idx] for idx in order_indices]
                self.bin_order.append(order)
                
                # Target bin is the first one in the order
                target_name = order[0]
                self.target_bin_name.append(target_name)
                self.target_bin_list.append(self.bin_dict[target_name])
            
            # For single environment, also store as simple attributes for compatibility
            if b == 1:
                self.target_bin_name = self.target_bin_name[0]
                self.target_bin = self.target_bin_list[0]
                self.bin_order = self.bin_order[0]

    def evaluate(self):
        pos_obj = self.obj.pose.p
        is_obj_grasped = self.agent.is_grasping(self.obj)
        
        # Check if sphere is on the target bin (first bin in the random order)
        b = len(pos_obj)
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
        
        success = is_obj_on_target_bin & (~is_obj_grasped)
        return {
            "is_obj_grasped": is_obj_grasped,
            "is_obj_on_target_bin": is_obj_on_target_bin,
            "target_bin_name": self.target_bin_name if b == 1 else self.target_bin_name,
            "bin_order": self.bin_order if b == 1 else self.bin_order,
            "success": success,
        }

    def _get_obs_extra(self, info: Dict):
        obs = dict(
            is_grasped=info["is_obj_grasped"],
            tcp_pose=self.agent.tcp.pose.raw_pose,
            bin_left_pos=self.bin_left.pose.p,
            bin_right_pos=self.bin_right.pose.p,
            bin_front_pos=self.bin_front.pose.p,
            bin_back_pos=self.bin_back.pose.p,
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

        # grasp and place reward (use target bin based on order)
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