from typing import Any, Dict, Union

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from nebula.core.embodiment.robots import Fetch, Panda
from nebula.core.simulation.engine import BaseEnv
from nebula.core.sensors.camera import CameraConfig
from nebula.utils import sapien_utils
from nebula.utils.building import actors
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs import Pose
from nebula.utils.structs.types import Array, GPUMemoryConfig, SimConfig


@register_env("Dynamic-PushCube-Hard", max_episode_steps=150)
class DynamicPushCubeHardEnv(BaseEnv):
    """
    **Task Description:**
    Combination of Easy + Medium: Push the cube to the target area while the cube's
    friction slowly drifts AND a sphere hits the cube mid-task, displacing it.
    The robot must adapt to both changing dynamics and sudden disturbances.

    **Randomizations:**
    - Friction drift rate randomized.
    - Collision sphere timing and direction randomized.

    **Success Conditions:**
    - The cube is pushed into the target area and remains on the table.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    goal_radius = 0.1
    cube_half_size = 0.02

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._step_count = 0
        self._collision_step = 30
        self._collision_fired = False
        self._friction_drift_rate = 0.001
        self._base_friction = 0.3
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
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose=pose, width=512, height=512,
                            fov=1, near=0.01, far=100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        self.obj = actors.build_cube(
            self.scene, half_size=self.cube_half_size,
            color=np.array([12, 42, 160, 255]) / 255,
            name="cube", body_type="dynamic",
            initial_pose=sapien.Pose(p=[0, 0, self.cube_half_size]))

        self.goal_region = actors.build_red_white_target(
            self.scene, radius=self.goal_radius, thickness=1e-5,
            name="goal_region", add_collision=False, body_type="kinematic",
            initial_pose=sapien.Pose(p=[0, 0, 1e-3]))

        self.collision_sphere = actors.build_sphere(
            self.scene, radius=0.015,
            color=np.array([255, 100, 0, 255]) / 255,
            name="collision_sphere", body_type="dynamic",
            initial_pose=sapien.Pose(p=[0, 0, -1]))

        self._friction_drift_rate = np.random.uniform(0.0005, 0.002)
        self._base_friction = np.random.uniform(0.2, 0.4)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._step_count = 0
            self._collision_fired = False
            self._collision_step = np.random.randint(15, 26)

            xyz = torch.zeros((b, 3))
            xyz[..., 0] = 0.0; xyz[..., 1] = 0.0; xyz[..., 2] = self.cube_half_size
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))

            target_xyz = xyz.clone()
            target_xyz[..., 0] += 0.1 + self.goal_radius
            target_xyz[..., 2] = 1e-3
            self.goal_region.set_pose(Pose.create_from_pq(
                p=target_xyz, q=euler2quat(0, np.pi / 2, 0)))

            hidden = torch.zeros((b, 3)); hidden[..., 2] = -1
            self.collision_sphere.set_pose(Pose.create_from_pq(p=hidden, q=[1, 0, 0, 0]))
            self.collision_sphere.set_linear_velocity(torch.zeros((b, 3)))

    def step(self, action):
        self._step_count += 1

        # Friction drift
        new_friction = self._base_friction + self._friction_drift_rate * self._step_count
        for body in self.obj._objs:
            for comp in body.components:
                if hasattr(comp, 'get_collision_shapes'):
                    for cs in comp.get_collision_shapes():
                        mat = cs.get_physical_material()
                        mat.set_static_friction(new_friction)
                        mat.set_dynamic_friction(new_friction)

        # Fire collision sphere
        if self._step_count == self._collision_step and not self._collision_fired:
            self._collision_fired = True
            b = self.num_envs
            cube_pos = self.obj.pose.p
            direction = np.random.choice([-1, 1])
            spawn_pos = cube_pos.clone()
            spawn_pos[..., 1] = direction * 0.05
            spawn_pos[..., 2] = self.cube_half_size
            self.collision_sphere.set_pose(Pose.create_from_pq(p=spawn_pos, q=[1, 0, 0, 0]))
            vel = torch.zeros((b, 3), device=self.device)
            vel[..., 1] = -direction * 2.0  # toward cube
            self.collision_sphere.set_linear_velocity(vel)

        return super().step(action)

    def evaluate(self):
        cube_diag = self.cube_half_size * np.sqrt(2)
        is_obj_placed = (
            torch.linalg.norm(
                self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1
            ) < self.goal_radius + cube_diag
        ) & (self.obj.pose.p[..., 2] > 0) & (self.obj.pose.p[..., 2] < self.cube_half_size + 5e-3)
        return {"success": is_obj_placed}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(goal_pos=self.goal_region.pose.p, obj_pose=self.obj.pose.raw_pose)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: Dict):
        tcp_push_pose = Pose.create_from_pq(
            p=self.obj.pose.p + torch.tensor([-self.cube_half_size - 0.005, 0, 0], device=self.device))
        tcp_to_push_dist = torch.linalg.norm(tcp_push_pose.p - self.agent.tcp.pose.p, axis=1)
        reaching_reward = 1 - torch.tanh(5 * tcp_to_push_dist)
        reached = tcp_to_push_dist < 0.01
        obj_to_goal_dist = torch.linalg.norm(
            self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        place_reward = 1 - torch.tanh(5 * obj_to_goal_dist)
        reward = reaching_reward + place_reward * reached
        reward[info["success"]] = 4
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 4.0
