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


OBJECTS = [
    ("red_small",  np.array([220, 30, 30, 255]) / 255,  0.02),
    ("blue",       np.array([30, 30, 220, 255]) / 255,   0.02),
    ("green_large",np.array([30, 180, 30, 255]) / 255,   0.025),
    ("red_large",  np.array([220, 30, 30, 255]) / 255,   0.025),
]

INSTRUCTIONS = [('Pick the small red cube on the left side.', 0), ('Pick the large green cube closest to center.', 2), ('Pick the large red cube on the right side.', 3), ('Pick the blue medium cube in the middle.', 1)]

@register_env("Language-Ambiguity-Hard", max_episode_steps=50)
class LanguageAmbiguityHardEnv(BaseEnv):
    """Language grounding with >3 attributes to resolve ambiguity."""

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]
    POSITIONS = [(-0.12, -0.06), (-0.12, 0.06), (-0.04, -0.06), (-0.04, 0.06)]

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

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.task_instruction = ""
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        self.obj_list = []
        for name, color, hs in OBJECTS:
            cube = actors.build_cube(
                self.scene, half_size=hs, color=color,
                name=name, body_type="dynamic",
                initial_pose=Pose.create_from_pq(p=[0, 0, hs], q=[1, 0, 0, 0]))
            self.obj_list.append((cube, hs))

        idx = np.random.randint(0, len(INSTRUCTIONS))
        instr, target_idx = INSTRUCTIONS[idx]
        self.task_instruction = instr
        self.target_cube = self.obj_list[target_idx][0]

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]
            slots = list(range(len(self.POSITIONS)))
            np.random.shuffle(slots)
            for i, (cube, hs) in enumerate(self.obj_list):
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
