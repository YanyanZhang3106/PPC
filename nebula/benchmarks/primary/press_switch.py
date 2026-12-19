from typing import Any, Dict, Union
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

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

@register_env("Primary-PressSwitch", max_episode_steps=200)
class PrimaryPressSwitchEnv(BaseEnv):
    """
    **Task Description:**
    A time-critical manipulation task where the robot must press a switch within a time limit.
    The robot has a limited time to press the switch. If the robot fails to press the switch 
    within the time limit, the episode fails.

    **Randomizations:**
    - Switch position is randomized within robot's reach
    - Switch has randomized z-axis rotation

    **Success Conditions:**
    - The switch is pressed (robot is close enough to activate it)
    - The robot is static after pressing the switch
    - Time limit has not expired

    **Failure Conditions:**
    - Time limit expires before switch is pressed

    **Time Pressure:**
    - Time limit begins immediately
    - Must press switch before timer expires
    - Dense reward encourages speed and efficiency
    """

    SUPPORTED_ROBOTS = ["panda", "fetch"]
    agent: Union[Panda, Fetch]

    # Task constants
    TIME_LIMIT = 3.0  # 3 seconds to complete task
    SWITCH_PRESS_THRESHOLD = 0.05  # Distance threshold for switch activation
    SWITCH_SIZE = 0.01  # Half-size of switch cube

    BUTTON_PATH = "./nebula/utils/building/assets/light_bulb/button.glb"

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        
        # Episode state variables
        self.timer_remaining = self.TIME_LIMIT
        self.switch_pressed = False
        self.episode_success = False
        self.episode_failed = False
        self.step_count = 0
        
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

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
            mount=self.agent.robot.links_map["panda_hand_tcp"],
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
        pose = sapien_utils.look_at([0.6, 0.6, 0.6], [0.0, 0.0, 0.2])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _build_switch(self):
        """Build a switch (button from GLB file)"""
        builder = self.scene.create_actor_builder()
        
        # Keep collision for press detection (adjust size to match your button)
        builder.add_box_collision(half_size=[self.SWITCH_SIZE, self.SWITCH_SIZE, self.SWITCH_SIZE])
        
        # Replace cube visual with button GLB file
        builder.add_visual_from_file(filename=self.BUTTON_PATH, scale=[0.05, 0.05, 0.05])
        
        # Set initial pose to prevent warning
        builder.initial_pose = sapien.Pose(p=[0, 0, 0])
        
        return builder.build_kinematic(name="switch")

    def _load_scene(self, options: dict):
        # Load table scene
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()
        
        # Create switch
        self.switch = self._build_switch()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            
            # Reset episode state
            self.timer_remaining = self.TIME_LIMIT
            self.switch_pressed = False
            self.episode_success = False
            self.episode_failed = False
            self.step_count = 0
            
            # Position switch within robot reach (front area)
            switch_xyz = torch.zeros((b, 3))
            switch_xyz[:, 0] = torch.rand((b,)) * 0.1 - 0.1   # [-0.1, 0] - front of table, robot reach
            switch_xyz[:, 1] = (torch.rand((b,)) - 0.5) * 0.15  # [-0.075, 0.075] - near center
            switch_xyz[:, 2] = self.SWITCH_SIZE  # Switch height
            
            # Random rotation for switch
            switch_q = randomization.random_quaternions(b, lock_x=True, lock_y=True, lock_z=False)
            switch_pose = Pose.create_from_pq(switch_xyz, switch_q)
            self.switch.set_pose(switch_pose)

    def _check_switch_press(self):
        """Check if robot is close enough to touch the switch"""
        tcp_pos = self.agent.tcp.pose.p
        switch_pos = self.switch.pose.p
        distance = torch.linalg.norm(tcp_pos - switch_pos, axis=1)
        
        # The threshold measures "touching" rather than "pressing"
        return distance <= self.SWITCH_PRESS_THRESHOLD

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Increment step counter
        self.step_count += 1
        
        # Update timer (assuming ~0.02s per step, which is typical for NEBULA)
        # Calculate steps equivalent to TIME_LIMIT
        time_limit_steps = int(self.TIME_LIMIT / 0.02)
        self.timer_remaining = max(0, self.TIME_LIMIT - (self.step_count * 0.02))
        
        # Check for timeout
        if self.step_count >= time_limit_steps and not self.switch_pressed:
            self.episode_failed = True
        
        # Check for switch press
        if not self.switch_pressed:
            if self._check_switch_press().any():
                self.switch_pressed = True
                self.episode_success = True
        
        return obs, reward, terminated, truncated, info

    def evaluate(self):
        """Evaluate success/failure conditions"""
        # Success: switch was pressed and robot is static
        is_switch_pressed = torch.tensor([self.switch_pressed], device=self.device)
        is_robot_static = self.agent.is_static(0.2)
        
        # Failure: time expired
        is_time_expired = torch.tensor([self.timer_remaining <= 0], device=self.device)
        
        success = is_switch_pressed & is_robot_static
        failed = is_time_expired & (~is_switch_pressed)
        
        return {
            "success": success,
            "failed": failed,
            "is_switch_pressed": is_switch_pressed,
            "is_robot_static": is_robot_static,
            "timer_remaining": torch.tensor([self.timer_remaining], device=self.device),
        }

    def _get_obs_extra(self, info: Dict):
        """Additional observations"""
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            switch_pos=self.switch.pose.p,
            timer_remaining=torch.tensor([self.timer_remaining], device=self.device),
            switch_pressed=torch.tensor([self.switch_pressed], device=self.device),
        )
        
        if "state" in self.obs_mode:
            obs.update(
                tcp_to_switch_pos=self.switch.pose.p - self.agent.tcp.pose.p,
            )
        
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        """Compute dense reward for training"""
        reward = torch.zeros(self.num_envs, device=self.device)
        
        # Base reward for approaching switch
        tcp_pos = self.agent.tcp.pose.p
        switch_pos = self.switch.pose.p
        tcp_to_switch_dist = torch.linalg.norm(tcp_pos - switch_pos, axis=1)
        
        # Dense reaching reward (closer to switch = higher reward)
        reaching_reward = 2.0 * (1 - torch.tanh(5.0 * tcp_to_switch_dist))
        reward += reaching_reward
        
        # Time pressure reward (remaining time bonus)
        time_ratio = max(0, self.timer_remaining / self.TIME_LIMIT)
        time_bonus = 1.0 * time_ratio
        reward += time_bonus
        
        # Switch press reward
        if self.switch_pressed:
            reward += 5.0  # Major reward for successful switch press
            
            # Robot static reward (encourage stopping after pressing)
            if self.agent.is_static(0.2).any():
                reward += 2.0
        
        # Success reward
        if info["success"].any():
            reward += 10.0  # Maximum reward for task completion
        
        # Failure penalty
        if info["failed"].any():
            reward -= 3.0  # Penalty for timeout
        
        # Small step penalty to encourage efficiency
        reward -= 0.01
        
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        """Normalized reward (0-1 scale)"""
        max_reward = 20.0  # Approximate maximum possible reward
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward