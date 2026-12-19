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


@register_env("Spatial-PushCube-Easy", max_episode_steps=50)
class SpatialPushCubeEasyEnv(BaseEnv):
    """
    **Task Description:**
    Push the cube to the target goal region according to a randomly assigned order.
    There are four goal regions placed at left, right, front, and back of the cube's initial position.

    **Randomizations:**
    - The cube is initialized at a fixed position (x=0.0, y=0.0)
    - Four goal regions are placed at left, right, front, and back of the cube's initial position
    - Each episode, the four goal regions are randomly ordered, and the cube must be pushed to the first goal region in this order

    **Success Conditions:**
    - Any part of the cube (even just the edge) enters the target goal region (first in the random order) and the cube is still on the table.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]

    # Specify some supported robot types
    agent: Union[Panda, Fetch]

    # set some commonly used values
    goal_radius = 0.1
    cube_half_size = 0.02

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

        # we also add in red/white targets to visualize where we want the cube to be pushed to
        # we specify add_collisions=False as we only use this as a visual for videos and do not want it to affect the actual physics
        # we finally specify the body_type to be "kinematic" so that the object stays in place
        # Create 4 goal regions: left, right, front, back
        self.goal_region_left = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region_left",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )
        self.goal_region_right = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region_right",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )
        self.goal_region_front = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region_front",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )
        self.goal_region_back = actors.build_red_white_target(
            self.scene,
            radius=self.goal_radius,
            thickness=1e-5,
            name="goal_region_back",
            add_collision=False,
            body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]),
        )
        
        # Create mapping from direction names to goal region objects
        self.goal_region_dict = {
            "left": self.goal_region_left,
            "right": self.goal_region_right,
            "front": self.goal_region_front,
            "back": self.goal_region_back
        }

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

            # Cube is initialized at a fixed position
            xyz = torch.zeros((b, 3))
            xyz[..., 0] = 0.0  # fixed x position at center
            xyz[..., 1] = 0.0  # fixed y position at center
            xyz[..., 2] = self.cube_half_size
            q = [1, 0, 0, 0]
            obj_pose = Pose.create_from_pq(p=xyz, q=q)
            self.obj.set_pose(obj_pose)

            # Place four goal regions at left, right, front, and back of the cube's initial position
            goal_offset = 0.25  # distance from cube center to goal region center
            
            # Left goal region (negative y direction)
            left_goal_xyz = xyz.clone()
            left_goal_xyz[:, 1] -= goal_offset  # move left (negative y)
            left_goal_xyz[:, 2] = 1e-3  # on the table
            self.goal_region_left.set_pose(
                Pose.create_from_pq(
                    p=left_goal_xyz,
                    q=euler2quat(0, np.pi / 2, 0),
                )
            )
            
            # Right goal region (positive y direction)
            right_goal_xyz = xyz.clone()
            right_goal_xyz[:, 1] += goal_offset  # move right (positive y)
            right_goal_xyz[:, 2] = 1e-3  # on the table
            self.goal_region_right.set_pose(
                Pose.create_from_pq(
                    p=right_goal_xyz,
                    q=euler2quat(0, np.pi / 2, 0),
                )
            )
            
            # Front goal region (positive x direction)
            front_goal_xyz = xyz.clone()
            front_goal_xyz[:, 0] += goal_offset  # move front (positive x)
            front_goal_xyz[:, 2] = 1e-3  # on the table
            self.goal_region_front.set_pose(
                Pose.create_from_pq(
                    p=front_goal_xyz,
                    q=euler2quat(0, np.pi / 2, 0),
                )
            )
            
            # Back goal region (negative x direction)
            back_goal_xyz = xyz.clone()
            back_goal_xyz[:, 0] -= goal_offset  # move back (negative x)
            back_goal_xyz[:, 2] = 1e-3  # on the table
            self.goal_region_back.set_pose(
                Pose.create_from_pq(
                    p=back_goal_xyz,
                    q=euler2quat(0, np.pi / 2, 0),
                )
            )
            
            # Randomly assign order to goal regions each episode
            goal_directions = ["left", "right", "front", "back"]
            # Create random order for each environment
            self.goal_order = []
            self.target_goal_name = []
            self.target_goal_list = []
            
            # Use the environment's batched episode RNG for proper randomization
            for i in range(b):
                # Get the RNG for this environment
                env_rng = self._batched_episode_rng[i]
                # Generate random permutation for this environment
                order_indices = env_rng.permutation(4)
                order = [goal_directions[idx] for idx in order_indices]
                self.goal_order.append(order)
                
                # Target goal is the first one in the order
                target_name = order[0]
                self.target_goal_name.append(target_name)
                self.target_goal_list.append(self.goal_region_dict[target_name])
            
            # For single environment, also store as simple attributes for compatibility
            if b == 1:
                self.target_goal_name = self.target_goal_name[0]
                self.target_goal = self.target_goal_list[0]
                self.goal_order = self.goal_order[0]

    def evaluate(self):
        # success is achieved when any part of the cube (even just the edge) gets inside
        # the target goal region (first in the random order) and the cube is still on the surface.
        # We account for the cube's size by checking if the cube center is within goal_radius + cube_diagonal_half_len
        # of the goal center, which allows the cube edge to intersect the target circle.
        cube_diagonal_half_len = self.cube_half_size * np.sqrt(2)
        pos_obj = self.obj.pose.p
        b = len(pos_obj)
        
        # Check if cube is in the target goal region (first in the random order)
        is_obj_placed = torch.zeros(b, dtype=torch.bool, device=self.device)
        
        # Check each environment's target goal region
        for i in range(b):
            target_goal = self.target_goal_list[i]
            pos_goal = target_goal.pose.p[i:i+1]  # Get position for this environment
            dist = torch.linalg.norm(
                pos_obj[i:i+1, :2] - pos_goal[:, :2], axis=1
            )
            is_in_target = (
                dist < self.goal_radius + cube_diagonal_half_len
            ) & (pos_obj[i:i+1, 2] < self.cube_half_size + 15e-3)
            is_obj_placed[i] = is_in_target[0]

        return {
            "success": is_obj_placed,
            "target_goal_name": self.target_goal_name if b == 1 else self.target_goal_name,
            "goal_order": self.goal_order if b == 1 else self.goal_order,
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
                goal_left_pos=self.goal_region_left.pose.p,
                goal_right_pos=self.goal_region_right.pose.p,
                goal_front_pos=self.goal_region_front.pose.p,
                goal_back_pos=self.goal_region_back.pose.p,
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

        # compute a placement reward to encourage robot to move the cube to the center of the target goal region
        # we further multiply the place_reward by a mask reached so we only add the place reward if the robot has reached the desired push pose
        # This reward design helps train RL agents faster by staging the reward out.
        reached = tcp_to_push_pose_dist < 0.01
        obj_pos = self.obj.pose.p
        b = len(obj_pos)
        
        # Compute distance to each environment's target goal region
        obj_to_goal_dist = torch.zeros(b, device=self.device)
        for i in range(b):
            target_goal = self.target_goal_list[i]
            pos_goal = target_goal.pose.p[i:i+1]
            dist = torch.linalg.norm(obj_pos[i:i+1, :2] - pos_goal[:, :2], axis=1)
            obj_to_goal_dist[i] = dist[0]
        
        place_reward = 1 - torch.tanh(5 * obj_to_goal_dist)
        reward += place_reward * reached
        
        # Compute a z reward to encourage the robot to keep the cube on the table
        desired_obj_z = self.cube_half_size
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
