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


# Similar shape pairs: (target_name, target_build_fn, distractor_name, distractor_build_fn)
# Each build_fn returns (actor, z_offset)
def _build_cube(scene, color, name, hs):
    a = actors.build_cube(scene, half_size=hs, color=color, name=name, body_type="dynamic",
        initial_pose=Pose.create_from_pq(p=[0, 0, hs], q=[1, 0, 0, 0]))
    return a, hs

def _build_cuboid(scene, color, name, hs):
    stretch = np.random.uniform(1.4, 2.0)
    axis = np.random.randint(0, 3)
    half_sizes = [hs, hs, hs]
    half_sizes[axis] = round(hs * stretch, 4)
    a = actors.build_box(scene, half_sizes=half_sizes, color=color, name=name, body_type="dynamic",
        initial_pose=Pose.create_from_pq(p=[0, 0, half_sizes[2]], q=[1, 0, 0, 0]))
    return a, half_sizes[2]

def _build_cylinder(scene, color, name, hs):
    a = actors.build_cylinder(scene, radius=hs, half_length=round(hs * np.random.uniform(0.8, 1.2), 4),
        color=color, name=name, body_type="dynamic",
        initial_pose=Pose.create_from_pq(p=[0, 0, hs], q=[1, 0, 0, 0]))
    return a, hs

def _build_sphere(scene, color, name, hs):
    r = round(hs * np.random.uniform(0.9, 1.1), 4)
    a = actors.build_sphere(scene, radius=r, color=color, name=name, body_type="dynamic",
        initial_pose=Pose.create_from_pq(p=[0, 0, r], q=[1, 0, 0, 0]))
    return a, r

def _build_capsule(scene, color, name, hs):
    """Build a capsule (cylinder with rounded ends)."""
    builder = scene.create_actor_builder()
    mat = sapien.render.RenderMaterial(base_color=color)
    r = hs
    hl = round(hs * np.random.uniform(0.6, 1.0), 4)
    builder.add_capsule_collision(radius=r, half_length=hl)
    builder.add_capsule_visual(radius=r, half_length=hl, material=mat)
    builder.initial_pose = sapien.Pose(p=[0, 0, r])
    a = builder.build(name=name)
    return a, r

# Similar-but-different shape pairs for medium difficulty
# Excluded: sphere/cube, sphere/cylinder, cube/cylinder, sphere/capsule, cube/capsule (in Easy)
SHAPE_PAIRS = [
    ("cube",     _build_cube,     "cuboid",   _build_cuboid),
    ("cuboid",   _build_cuboid,   "cube",     _build_cube),
    ("sphere",   _build_sphere,   "cuboid",   _build_cuboid),
    ("cuboid",   _build_cuboid,   "sphere",   _build_sphere),
    ("cylinder", _build_cylinder, "cuboid",   _build_cuboid),
    ("cuboid",   _build_cuboid,   "cylinder", _build_cylinder),
    ("cylinder", _build_cylinder, "capsule",  _build_capsule),
    ("capsule",  _build_capsule,  "cylinder", _build_cylinder),
]


@register_env("Perception-Shape-Medium", max_episode_steps=50)
class PerceptionShapeMediumEnv(BaseEnv):
    """Pick the target from two objects with similar but different shapes. Random shape pair + color."""

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]
    POSITIONS = [(-0.08, -0.06), (-0.08, 0.06)]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.task_instruction = ""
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

        # Fixed size and fixed color (red) — only shape varies
        hs = 0.02
        color = np.array([220, 30, 30, 255]) / 255

        idx = np.random.randint(0, len(SHAPE_PAIRS)); t_name, t_fn, d_name, d_fn = SHAPE_PAIRS[idx]
        self.target_obj, self._target_z = t_fn(self.scene, color, "target_obj", hs)
        self.distractor_obj, self._distractor_z = d_fn(self.scene, color, "distractor_obj", hs)
        self.task_instruction = f"Pick the {t_name}."

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]
            slots = [0, 1]
            np.random.shuffle(slots)
            objs = [(self.target_obj, self._target_z),
                    (self.distractor_obj, self._distractor_z)]
            for i, (obj, z) in enumerate(objs):
                pos = self.POSITIONS[slots[i]]
                xyz = torch.zeros((b, 3))
                xyz[..., 0] = pos[0]; xyz[..., 1] = pos[1]; xyz[..., 2] = z
                obj.set_pose(Pose.create_from_pq(p=xyz, q=q))

    def evaluate(self):
        return {"success": self.agent.is_grasping(self.target_obj)}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            obs.update(target_pose=self.target_obj.pose.raw_pose,
                       tcp_to_target_pos=self.target_obj.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        dist = torch.linalg.norm(self.agent.tcp.pose.p - self.target_obj.pose.p, axis=1)
        reward = 2 * (1 - torch.tanh(5 * dist))
        reward[info["success"]] = 10.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0
