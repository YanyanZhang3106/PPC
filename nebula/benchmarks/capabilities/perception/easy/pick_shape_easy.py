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


# Obvious shape pairs: obviously different shapes
# (target_type, target_kwargs, distractor_type, distractor_kwargs)
# Easy: obviously different shapes (sphere/cube/cylinder only, no capsule/cuboid)
SHAPE_PAIRS = [
    ("sphere",   {"radius": 0.02}, "cube",     {"half_size": 0.02}),
    ("cube",     {"half_size": 0.02}, "sphere", {"radius": 0.02}),
    ("sphere",   {"radius": 0.02}, "cylinder", {"radius": 0.015, "half_length": 0.025}),
    ("cylinder", {"radius": 0.015, "half_length": 0.025}, "sphere", {"radius": 0.02}),
    ("cube",     {"half_size": 0.02}, "cylinder", {"radius": 0.015, "half_length": 0.025}),
    ("cylinder", {"radius": 0.015, "half_length": 0.025}, "cube", {"half_size": 0.02}),
]

def _build_capsule(scene, color, name, radius, half_length):
    """Build a capsule actor."""
    builder = scene.create_actor_builder()
    mat = sapien.render.RenderMaterial(base_color=color)
    builder.add_capsule_collision(radius=radius, half_length=half_length)
    builder.add_capsule_visual(radius=radius, half_length=half_length, material=mat)
    builder.initial_pose = sapien.Pose(p=[0, 0, radius])
    return builder.build(name=name)

def _build_shape(scene, shape_type, kwargs, color, name):
    """Build an actor of the given shape type."""
    if shape_type == "sphere":
        return actors.build_sphere(scene, color=color, name=name, body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, kwargs["radius"]], q=[1, 0, 0, 0]),
            **kwargs)
    elif shape_type == "cube":
        return actors.build_cube(scene, color=color, name=name, body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, kwargs["half_size"]], q=[1, 0, 0, 0]),
            **kwargs)
    elif shape_type == "cylinder":
        return actors.build_cylinder(scene, color=color, name=name, body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, kwargs["radius"]], q=[1, 0, 0, 0]),
            **kwargs)
    elif shape_type == "capsule":
        return _build_capsule(scene, color, name, **kwargs)

def _get_z_offset(shape_type, kwargs):
    """Get the z offset to place object on table surface."""
    if shape_type == "sphere":
        return kwargs["radius"]
    elif shape_type == "cube":
        return kwargs["half_size"]
    elif shape_type == "cylinder":
        return kwargs["radius"]
    elif shape_type == "capsule":
        return kwargs["radius"]


@register_env("Perception-Shape-Easy", max_episode_steps=50)
class PerceptionShapeEasyEnv(BaseEnv):
    """
    **Task Description:**
    Pick the target object from two objects with obviously different shapes.
    Each episode randomly selects a shape pair (sphere vs cube, cube vs cylinder, etc.)
    and a random color. Both objects share the same color.

    **Randomizations:**
    - Shape pair is randomly selected each episode.
    - Object color is randomized each episode.

    **Success Conditions:**
    - The target object is grasped by the robot.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._pair_idx = 0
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

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        # Random shape pair and color
        self._pair_idx = np.random.randint(0, len(SHAPE_PAIRS))
        t_type, t_kw, d_type, d_kw = SHAPE_PAIRS[self._pair_idx]
        self._target_shape = t_type
        self._distractor_shape = d_type
        self._target_kw = t_kw
        self._distractor_kw = d_kw

        # Fixed color (red) and fixed size — only shape varies
        color = np.array([220, 30, 30, 255]) / 255

        self.target_obj = _build_shape(self.scene, t_type, t_kw, color, "target_obj")
        self.distractor_obj = _build_shape(self.scene, d_type, d_kw, color, "distractor_obj")

        self.task_instruction = f"Pick the {t_type}."

    POSITIONS = [(-0.08, -0.06), (-0.08, 0.06)]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]

            # Shuffle target/distractor positions
            objs = [(self.target_obj, self._target_shape, self._target_kw),
                    (self.distractor_obj, self._distractor_shape, self._distractor_kw)]
            slots = list(range(len(self.POSITIONS)))
            np.random.shuffle(slots)
            for i, (obj, shape, kw) in enumerate(objs):
                pos = self.POSITIONS[slots[i]]
                xyz = torch.zeros((b, 3))
                xyz[..., 0] = pos[0]; xyz[..., 1] = pos[1]
                xyz[..., 2] = _get_z_offset(shape, kw)
                obj.set_pose(Pose.create_from_pq(p=xyz, q=q))

    def evaluate(self):
        is_target_grasped = self.agent.is_grasping(self.target_obj)
        is_distractor_grasped = self.agent.is_grasping(self.distractor_obj)
        return {
            "is_target_grasped": is_target_grasped,
            "is_distractor_grasped": is_distractor_grasped,
            "success": is_target_grasped,
        }

    def _get_obs_extra(self, info: Dict):
        obs = dict(is_target_grasped=info["is_target_grasped"],
                   tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            obs.update(
                target_pose=self.target_obj.pose.raw_pose,
                distractor_pose=self.distractor_obj.pose.raw_pose,
                tcp_to_target_pos=self.target_obj.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        dist = torch.linalg.norm(
            self.agent.tcp.pose.p - self.target_obj.pose.p, axis=1)
        reward = 2 * (1 - torch.tanh(5 * dist))
        reward[info["is_target_grasped"]] = 5.0
        reward[info["success"]] = 10.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0
