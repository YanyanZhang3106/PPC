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


@register_env("Spatial-PlaceSphere-Hard", max_episode_steps=80)
class SpatialPlaceSphereHardEnv(BaseEnv):
    """
    **Task Description:**
    Place the sphere into a 3D container with walls. The container type is randomly
    chosen: cup (cylinder with walls), small box (cube with walls), or cylindrical tube.
    The robot must place the sphere so it rests inside the container.

    **Randomizations:**
    - Container type randomly chosen each episode.
    - Container position randomized.

    **Success Conditions:**
    - Sphere is inside the container (xy within container bounds, z on container floor).
    - Gripper is open.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    sphere_radius = 0.02
    # Container specs: inner radius/half_size must be > sphere_radius
    container_inner = 0.035  # inner half-size or radius
    container_wall_thickness = 0.005
    container_wall_height = 0.04
    container_floor_thickness = 0.005

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.task_instruction = ""
        self._container_type = "cup"
        self._container_pos = np.array([0.05, 0.0])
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

    def _build_box_container(self, cx, cy):
        """Box container with 4 walls and a floor."""
        builder = self.scene.create_actor_builder()
        inner = self.container_inner
        t = self.container_wall_thickness
        h = self.container_wall_height
        ft = self.container_floor_thickness
        gray = sapien.render.RenderMaterial(base_color=[0.55, 0.45, 0.35, 1.0])

        # Floor
        builder.add_box_collision(sapien.Pose([0, 0, ft / 2]), [inner + t, inner + t, ft / 2])
        builder.add_box_visual(sapien.Pose([0, 0, ft / 2]), [inner + t, inner + t, ft / 2], material=gray)
        # 4 walls
        dz = ft + h / 2
        builder.add_box_collision(sapien.Pose([-inner, 0, dz]), [t, inner + t, h / 2])
        builder.add_box_visual(sapien.Pose([-inner, 0, dz]), [t, inner + t, h / 2], material=gray)
        builder.add_box_collision(sapien.Pose([inner, 0, dz]), [t, inner + t, h / 2])
        builder.add_box_visual(sapien.Pose([inner, 0, dz]), [t, inner + t, h / 2], material=gray)
        builder.add_box_collision(sapien.Pose([0, -inner, dz]), [inner + t, t, h / 2])
        builder.add_box_visual(sapien.Pose([0, -inner, dz]), [inner + t, t, h / 2], material=gray)
        builder.add_box_collision(sapien.Pose([0, inner, dz]), [inner + t, t, h / 2])
        builder.add_box_visual(sapien.Pose([0, inner, dz]), [inner + t, t, h / 2], material=gray)

        builder.initial_pose = sapien.Pose(p=[cx, cy, 0])
        return builder.build_kinematic(name="container")

    def _build_cup_container(self, cx, cy):
        """Cylindrical cup: cylinder shell with a flat bottom."""
        builder = self.scene.create_actor_builder()
        r = self.container_inner
        t = self.container_wall_thickness
        h = self.container_wall_height
        ft = self.container_floor_thickness
        brown = sapien.render.RenderMaterial(base_color=[0.55, 0.45, 0.35, 1.0])

        # Floor (use a cylinder for round floor)
        builder.add_cylinder_collision(sapien.Pose([0, 0, ft / 2]), r + t, ft / 2)
        builder.add_cylinder_visual(sapien.Pose([0, 0, ft / 2]), r + t, ft / 2, material=brown)

        # Approximate cylindrical wall with box segments (8 sides)
        dz = ft + h / 2
        n_sides = 8
        for i in range(n_sides):
            angle = 2 * np.pi * i / n_sides
            wx = r * np.cos(angle)
            wy = r * np.sin(angle)
            # Each wall segment
            seg_half_len = r * np.sin(np.pi / n_sides)
            q = [np.cos(angle / 2 + np.pi / 4), 0, 0, np.sin(angle / 2 + np.pi / 4)]
            builder.add_box_collision(sapien.Pose([wx, wy, dz]), [t, seg_half_len, h / 2])
            builder.add_box_visual(sapien.Pose([wx, wy, dz]), [t, seg_half_len, h / 2], material=brown)

        builder.initial_pose = sapien.Pose(p=[cx, cy, 0])
        return builder.build_kinematic(name="container")

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        self.obj = actors.build_sphere(
            self.scene, radius=self.sphere_radius,
            color=np.array([12, 42, 160, 255]) / 255,
            name="sphere", body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.sphere_radius], q=[1, 0, 0, 0]))

        # Random container type and position
        self._container_type = np.random.choice(["box", "cup"])
        self._container_pos = np.array([
            np.random.uniform(0.0, 0.1),
            np.random.uniform(-0.1, 0.1)
        ])

        if self._container_type == "box":
            self.container = self._build_box_container(*self._container_pos)
            self.task_instruction = "Place the sphere into the box."
        else:
            self.container = self._build_cup_container(*self._container_pos)
            self.task_instruction = "Place the sphere into the cup."

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]

            # Sphere at fixed starting position
            xyz = torch.zeros((b, 3))
            xyz[..., 0] = -0.075; xyz[..., 2] = self.sphere_radius
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=q))

            # Container at randomized position
            c_xyz = torch.zeros((b, 3))
            c_xyz[..., 0] = self._container_pos[0]
            c_xyz[..., 1] = self._container_pos[1]
            self.container.set_pose(Pose.create_from_pq(p=c_xyz, q=q))

    def evaluate(self):
        pos_obj = self.obj.pose.p
        c_pos = self.container.pose.p
        offset = pos_obj - c_pos
        xy_dist = torch.linalg.norm(offset[..., :2], axis=1)
        inside_xy = xy_dist <= self.container_inner
        # z: sphere should rest on container floor
        expected_z = self.container_floor_thickness + self.sphere_radius
        z_ok = torch.abs(offset[..., 2] - expected_z) <= 0.015
        is_inside = inside_xy & z_ok
        is_grasped = self.agent.is_grasping(self.obj)
        success = is_inside & (~is_grasped)
        return {"success": success, "is_inside": is_inside, "is_grasped": is_grasped}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose, is_grasped=info["is_grasped"])
        if "state" in self.obs_mode:
            obs.update(obj_pose=self.obj.pose.raw_pose,
                       container_pos=self.container.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        tcp_pos = self.agent.tcp.pose.p
        obj_pos = self.obj.pose.p
        dist = torch.linalg.norm(tcp_pos - obj_pos, axis=1)
        reward = 2 * (1 - torch.tanh(5 * dist))
        reward[info["is_grasped"]] = 4.0
        c_dist = torch.linalg.norm(obj_pos[..., :2] - self.container.pose.p[..., :2], axis=1)
        place_reward = 1 - torch.tanh(5 * c_dist)
        reward[info["is_grasped"]] += place_reward[info["is_grasped"]]
        reward[info["success"]] = 8.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8.0
