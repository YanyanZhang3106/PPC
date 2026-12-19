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


# Obvious color pairs: RGB distance > 150 (high contrast, no ambiguity)
# Each entry: (target_name, target_rgb, distractor_name, distractor_rgb)
COLOR_PAIRS = [
    ("red",    [220, 30, 30],   "blue",    [30, 30, 220]),    # 269
    ("red",    [220, 30, 30],   "green",   [30, 180, 30]),    # 242
    ("blue",   [30, 30, 220],   "yellow",  [220, 200, 30]),   # 318
    ("green",  [30, 180, 30],   "purple",  [150, 30, 200]),   # 257
    ("yellow", [220, 200, 30],  "cyan",    [30, 200, 200]),   # 255
    ("orange", [220, 120, 30],  "cyan",    [30, 200, 200]),   # 267
    ("red",    [220, 30, 30],   "cyan",    [30, 200, 200]),   # 306
    ("blue",   [30, 30, 220],   "orange",  [220, 120, 30]),   # 283
    ("green",  [30, 180, 30],   "pink",    [220, 100, 150]),  # 239
    ("purple", [150, 30, 200],  "yellow",  [220, 200, 30]),   # 250
    # Reversed pairs
    ("blue",   [30, 30, 220],   "red",     [220, 30, 30]),    # 269
    ("green",  [30, 180, 30],   "red",     [220, 30, 30]),    # 242
    ("yellow", [220, 200, 30],  "blue",    [30, 30, 220]),    # 318
    ("purple", [150, 30, 200],  "green",   [30, 180, 30]),    # 257
    ("cyan",   [30, 200, 200],  "yellow",  [220, 200, 30]),   # 255
    ("cyan",   [30, 200, 200],  "orange",  [220, 120, 30]),   # 267
    ("cyan",   [30, 200, 200],  "red",     [220, 30, 30]),    # 306
    ("orange", [220, 120, 30],  "blue",    [30, 30, 220]),    # 283
    ("pink",   [220, 100, 150], "green",   [30, 180, 30]),    # 239
    ("yellow", [220, 200, 30],  "purple",  [150, 30, 200]),   # 250
]


@register_env("Perception-Color-Easy", max_episode_steps=50)
class PerceptionColorEasyEnv(BaseEnv):
    """Pick the cube with an obviously different color. Two cubes with high color contrast."""

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]
    cube_half_size = 0.02
    POSITIONS = [(-0.08, -0.06), (-0.08, 0.06)]

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self._target_color_name = "red"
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

        # Pick a pair with high color contrast (RGB dist > 150)
        pair = COLOR_PAIRS[np.random.randint(0, len(COLOR_PAIRS))]
        t_name, t_rgb, d_name, d_rgb = pair
        self._target_color_name = t_name
        target_rgb = np.append(np.array(t_rgb) / 255, 1.0)
        distractor_rgb = np.append(np.array(d_rgb) / 255, 1.0)

        self.target_cube = actors.build_cube(
            self.scene, half_size=self.cube_half_size, color=target_rgb,
            name="target_cube", body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.cube_half_size], q=[1, 0, 0, 0]))
        self.distractor_cube = actors.build_cube(
            self.scene, half_size=self.cube_half_size, color=distractor_rgb,
            name="distractor_cube", body_type="dynamic",
            initial_pose=Pose.create_from_pq(p=[0, 0, self.cube_half_size], q=[1, 0, 0, 0]))

        self.task_instruction = f"Pick the {self._target_color_name} cube."

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]
            hs = self.cube_half_size
            slots = list(range(2))
            np.random.shuffle(slots)
            for i, cube in enumerate([self.target_cube, self.distractor_cube]):
                pos = self.POSITIONS[slots[i]]
                xyz = torch.zeros((b, 3))
                xyz[..., 0] = pos[0]; xyz[..., 1] = pos[1]; xyz[..., 2] = hs
                cube.set_pose(Pose.create_from_pq(p=xyz, q=q))

    def evaluate(self):
        return {"success": self.agent.is_grasping(self.target_cube)}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            obs.update(target_cube_pose=self.target_cube.pose.raw_pose,
                       tcp_to_target_pos=self.target_cube.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict):
        dist = torch.linalg.norm(self.agent.tcp.pose.p - self.target_cube.pose.p, axis=1)
        reward = 2 * (1 - torch.tanh(5 * dist))
        reward[info["success"]] = 10.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0
