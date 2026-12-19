from typing import Any, Dict, Union

import numpy as np
import sapien
import torch
import torch.random
from transforms3d.euler import euler2quat

from nebula.core.embodiment.robots import Fetch, Panda
from nebula.core.simulation.engine import BaseEnv
from nebula.core.sensors.camera import CameraConfig
from nebula.utils import common, sapien_utils
from nebula.utils.building import actors
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs import Pose
from nebula.utils.structs.types import Array, GPUMemoryConfig, SimConfig


@register_env("Spatial-PushCube-Medium", max_episode_steps=50)
class SpatialPushCubeMediumEnv(BaseEnv):
    """
    **Task Description:**
    Push the cube to the target area according to a randomly assigned command (upper or lower).
    The cube starts at one end of a long cuboid. There is a target area at the other end of the cuboid (on top), and another target area on the table close to the cuboid.

    **Randomizations:**
    - The cube is initialized at one end of the long cuboid (left/negative x end)
    - The long cuboid is positioned at the center (x=0.0, y=0.0)
    - The upper target is positioned at the other end of the cuboid (right/positive x end, on top)
    - The lower target is positioned on the table, in front of the cuboid (positive y direction)
    - Each episode, the target is randomly chosen: "upper" (push to target on cuboid) or "lower" (push to target on table)

    **Success Conditions:**
    - If command is "upper": any part of the cube enters the target at the other end of the cuboid and the cube is still on top of the cuboid.
    - If command is "lower": any part of the cube enters the target on the table and the cube is still on the table.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]

    # Specify some supported robot types
    agent: Union[Panda, Fetch]

    # set some commonly used values
    cube_half_size = 0.02
    # Target area dimensions
    target_radius = 0.05  # radius of the target areas (smaller for more precision)
    # Long cuboid dimensions (long along x-axis)
    cuboid_half_size = [0.15, 0.08, 0.03]  # [x, y, z] half sizes - long in x direction

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        # specifying robot_uids="panda" as the default means gym.make("PushCube-v1") will default to using the panda arm.
        self.robot_init_qpos_noise = robot_init_qpos_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # Specify default simulation/gpu memory configurations to override any default values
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
        # registers a more high-definition (512x512) camera used just for rendering when render_mode="rgb_array" or calling env.render_rgb_array()
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig(
            "render_camera", pose=pose, width=512, height=512, fov=1, near=0.01, far=100
        )

    def _load_agent(self, options: dict):
        # set a reasonable initial pose for the agent that doesn't intersect other objects
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))


    def _load_scene(self, options: dict):
        # we use a prebuilt scene builder class that automatically loads in a floor and table.
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        # we then add the cube that we want to push and give it a color and size using a convenience build_cube function
        # we specify the body_type to be "dynamic" as it should be able to move when touched by other objects / the robot
        # finally we specify an initial pose for the cube so that it doesn't collide with other objects initially
        self.obj = actors.build_cube(
            self.scene,
            half_size=self.cube_half_size,
            color=np.array([12, 42, 160, 255]) / 255,
            name="cube",
            body_type="dynamic",
            initial_pose=sapien.Pose(p=[0, 0, self.cube_half_size]),
        )

        # Create one long cuboid
        self.cuboid = actors.build_box(
            self.scene,
            half_sizes=self.cuboid_half_size,
            color=np.array([0.7, 0.7, 0.7, 1.0]),  # gray color
            name="cuboid",
            body_type="static",
            initial_pose=sapien.Pose(p=[0, 0, self.cuboid_half_size[2]]),
        )
        
        # Create target area on top of the top cuboid
        self.target_upper = actors.build_red_white_target(
            self.scene,
            radius=self.target_radius,
            thickness=1e-5,
            name="target_upper",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )
        
        # Create target area on top of the bottom cuboid
        self.target_lower = actors.build_red_white_target(
            self.scene,
            radius=self.target_radius,
            thickness=1e-5,
            name="target_lower",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )

        # optionally you can automatically hide some Actors from view by appending to the self._hidden_objects list. When visual observations
        # are generated or env.render_sensors() is called or env.render() is called with render_mode="sensors", the actor will not show up.
        # This is useful if you intend to add some visual goal sites as e.g. done in PickCube that aren't actually part of the task
        # and are there just for generating evaluation videos.
        # self._hidden_objects.append(self.goal_region)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # use the torch.device context manager to automatically create tensors on CPU or CUDA depending on self.device, the device the environment runs on
        with torch.device(self.device):
            # the initialization functions where you as a user place all the objects and initialize their properties
            # are designed to support partial resets, where you generate initial state for a subset of the environments.
            # this is done by using the env_idx variable, which also tells you the batch size
            b = len(env_idx)
            # when using scene builders, you must always call .initialize on them so they can set the correct poses of objects in the prebuilt scene
            # note that the table scene is built such that z=0 is the surface of the table.
            self.table_scene.initialize(env_idx)

            # Position the long cuboid (centered)
            q = [1, 0, 0, 0]
            cuboid_pos = torch.zeros((b, 3))
            cuboid_pos[:, 0] = 0.0  # center x
            cuboid_pos[:, 1] = 0.0  # center y
            cuboid_pos[:, 2] = self.cuboid_half_size[2]  # on the table
            cuboid_pose = Pose.create_from_pq(p=cuboid_pos, q=q)
            self.cuboid.set_pose(cuboid_pose)
            
            # Cube is initialized at one end of the cuboid (left/negative x end), but inset from the edge
            xyz = cuboid_pos.clone()
            xyz[:, 0] = -self.cuboid_half_size[0] + 0.05  # inset from the left edge
            xyz[:, 2] = self.cuboid_half_size[2] * 2 + self.cube_half_size  # on top of the cuboid
            obj_pose = Pose.create_from_pq(p=xyz, q=q)
            self.obj.set_pose(obj_pose)
            
            # Position target at the other end of the cuboid (right/positive x end, on top), but inset from the edge
            target_upper_pos = cuboid_pos.clone()
            target_upper_pos[:, 0] = self.cuboid_half_size[0] - 0.05  # inset from the right edge
            target_upper_pos[:, 2] = self.cuboid_half_size[2] * 2 + 1e-3  # on top of the cuboid
            target_upper_pose = Pose.create_from_pq(
                p=target_upper_pos,
                q=euler2quat(0, np.pi / 2, 0),  # rotate to face up
            )
            self.target_upper.set_pose(target_upper_pose)
            
            # Position target on the table, horizontally aligned with cube's initial position
            target_lower_pos = cuboid_pos.clone()
            target_lower_pos[:, 0] = -self.cuboid_half_size[0] + 0.05  # same x as cube's initial position
            target_lower_pos[:, 1] = self.cuboid_half_size[1] + 0.05  # in front of the cuboid
            target_lower_pos[:, 2] = 1e-3  # on the table
            target_lower_pose = Pose.create_from_pq(
                p=target_lower_pos,
                q=euler2quat(0, np.pi / 2, 0),  # rotate to face up
            )
            self.target_lower.set_pose(target_lower_pose)
            
            # Randomly choose target: "upper" (target at top of slope) or "lower" (target at bottom of slope)
            self.target_type = []  # "upper" or "lower"
            self.target_list = []
            
            for i in range(b):
                # Use the environment's batched episode RNG for proper randomization
                env_rng = self._batched_episode_rng[i]
                # Randomly choose upper or lower
                is_upper = env_rng.rand() > 0.5
                if is_upper:
                    self.target_type.append("upper")
                    self.target_list.append(self.target_upper)
                else:
                    self.target_type.append("lower")
                    self.target_list.append(self.target_lower)
            
            # For single environment, also store as simple attributes for compatibility
            if b == 1:
                self.target_type = self.target_type[0]
                self.target = self.target_list[0]

    def evaluate(self):
        # success is achieved when any part of the cube (even just the edge) gets inside
        # the target area (upper or lower based on random command) and the cube is still on the surface.
        # We account for the cube's size by checking if the cube center is within target_radius + cube_diagonal_half_len
        cube_diagonal_half_len = self.cube_half_size * np.sqrt(2)
        pos_obj = self.obj.pose.p
        b = len(pos_obj)
        
        # Check if cube is in the upper target (on top of cuboid at the other end)
        pos_target_upper = self.target_upper.pose.p
        offset_upper = pos_obj - pos_target_upper
        dist_upper = torch.linalg.norm(offset_upper[..., :2], axis=1)
        # Check if cube is on top of the cuboid (z position should be on the cuboid top)
        z_upper = self.cuboid_half_size[2] * 2 + self.cube_half_size
        is_in_target_upper = (
            dist_upper < self.target_radius + cube_diagonal_half_len
        ) & (torch.abs(pos_obj[..., 2] - z_upper) < 15e-3)
        
        # Check if cube is in the lower target (on the table)
        pos_target_lower = self.target_lower.pose.p
        offset_lower = pos_obj - pos_target_lower
        dist_lower = torch.linalg.norm(offset_lower[..., :2], axis=1)
        # Check if cube is on the table (z position should be at table level)
        z_lower = self.cube_half_size
        is_in_target_lower = (
            dist_lower < self.target_radius + cube_diagonal_half_len
        ) & (torch.abs(pos_obj[..., 2] - z_lower) < 15e-3)
        
        # Success based on target type
        success = torch.zeros(b, dtype=torch.bool, device=self.device)
        for i in range(b):
            target = self.target_list[i]
            pos_target = target.pose.p[i:i+1]
            offset = pos_obj[i:i+1] - pos_target
            dist = torch.linalg.norm(offset[..., :2], axis=1)
            # Determine expected z position based on target
            if self.target_type[i] == "upper":
                expected_z = self.cuboid_half_size[2] * 2 + self.cube_half_size
            else:  # "lower"
                expected_z = self.cube_half_size
            is_in_target = (
                dist < self.target_radius + cube_diagonal_half_len
            ) & (torch.abs(pos_obj[i:i+1, 2] - expected_z) < 15e-3)
            success[i] = is_in_target[0]

        return {
            "success": success,
            "is_in_target_upper": is_in_target_upper,
            "is_in_target_lower": is_in_target_lower,
            "target_type": self.target_type if b == 1 else self.target_type,
        }

    def _get_obs_extra(self, info: Dict):
        # some useful observation info for solving the task includes the pose of the tcp (tool center point) which is the point between the
        # grippers of the robot
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
        )
        if self.obs_mode_struct.use_state:
            # if the observation mode requests to use state, we provide ground truth information about where the cube is.
            # for visual observation modes one should rely on the sensed visual data to determine where the cube is
            obs.update(
                target_upper_pos=self.target_upper.pose.p,
                target_lower_pos=self.target_lower.pose.p,
                cuboid_pos=self.cuboid.pose.p,
                obj_pose=self.obj.pose.raw_pose,
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: Dict):
        # We also create a pose marking where the robot should push the cube from that is easiest (pushing from behind the cube)
        tcp_push_pose = Pose.create_from_pq(
            p=self.obj.pose.p
            + torch.tensor([-self.cube_half_size - 0.005, 0, 0], device=self.device)
        )
        tcp_to_push_pose = tcp_push_pose.p - self.agent.tcp.pose.p
        tcp_to_push_pose_dist = torch.linalg.norm(tcp_to_push_pose, axis=1)
        reaching_reward = 1 - torch.tanh(5 * tcp_to_push_pose_dist)
        reward = reaching_reward

        # compute a placement reward to encourage robot to move the cube to the center of the target area
        # we further multiply the place_reward by a mask reached so we only add the place reward if the robot has reached the desired push pose
        # This reward design helps train RL agents faster by staging the reward out.
        reached = tcp_to_push_pose_dist < 0.01
        obj_pos = self.obj.pose.p
        b = len(obj_pos)
        
        # Compute distance to each environment's target area (upper or lower based on random command)
        obj_to_target_dist = torch.zeros(b, device=self.device)
        for i in range(b):
            target = self.target_list[i]
            pos_target = target.pose.p[i:i+1]
            dist = torch.linalg.norm(obj_pos[i:i+1, :2] - pos_target[:, :2], axis=1)
            obj_to_target_dist[i] = dist[0]
        
        place_reward = 1 - torch.tanh(5 * obj_to_target_dist)
        reward += place_reward * reached
        
        # Compute a z reward to encourage the robot to keep the cube at the correct height
        # The desired z depends on which target is active (upper or lower)
        desired_obj_z = torch.zeros(b, device=self.device)
        for i in range(b):
            if self.target_type[i] == "upper":
                # Cube should be on top of the cuboid
                desired_obj_z[i] = self.cuboid_half_size[2] * 2 + self.cube_half_size
            else:  # "lower"
                # Cube should be on the table
                desired_obj_z[i] = self.cube_half_size
        current_obj_z = self.obj.pose.p[..., 2]
        z_deviation = torch.abs(current_obj_z - desired_obj_z)
        z_reward = 1 - torch.tanh(5 * z_deviation)
        # We multiply the z reward by the place_reward and reached mask so that 
        #   we only add the z reward if the robot has reached the desired push pose
        #   and the z reward becomes more important as the robot gets closer to the goal.
        reward += place_reward * z_reward * reached

        # assign rewards to parallel environments that achieved success to the maximum of 3.
        reward[info["success"]] = 4
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        # this should be equal to compute_dense_reward / max possible reward
        max_reward = 4.0
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward
