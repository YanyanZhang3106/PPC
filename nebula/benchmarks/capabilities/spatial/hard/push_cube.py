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


@register_env("Spatial-PushCube-Hard", max_episode_steps=80)
class SpatialPushCubeHardEnv(BaseEnv):
    """
    **Task Description:**
    A U-shaped fence (3 walls forming a partially enclosed area with one opening) is
    on the table. The robot must either push the cube from outside into the enclosure,
    or from inside to outside, based on the randomly chosen task.

    **Randomizations:**
    - Task type: "push_inside" or "push_outside" each episode.
    - Fence opening direction randomized (faces left or right).

    **Success Conditions:**
    - push_inside: cube center is inside the U-fence area.
    - push_outside: cube center is outside the U-fence area.
    """

    SUPPORTED_ROBOTS = ["panda", "fetch", "xarm6_with_gripper"]
    agent: Union[Panda, Fetch]

    cube_half_size = 0.02
    # Fence dimensions
    fence_wall_thickness = 0.005
    fence_wall_height = 0.04
    fence_inner_half_x = 0.06  # half-length of enclosure along x
    fence_inner_half_y = 0.06  # half-width of enclosure along y

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.task_type = "push_inside"
        self.task_instruction = ""
        self._fence_center = np.array([0.05, 0.0])
        self._opening_dir = 1  # +1 or -1 for y direction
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

    def _build_u_fence(self, center_x, center_y, opening_dir):
        """Build a U-shaped fence. opening_dir: +1 opens toward +y, -1 opens toward -y."""
        builder = self.scene.create_actor_builder()
        t = self.fence_wall_thickness
        hx = self.fence_inner_half_x
        hy = self.fence_inner_half_y
        h = self.fence_wall_height
        gray = sapien.render.RenderMaterial(base_color=[0.6, 0.6, 0.6, 1.0])

        # Back wall (opposite to opening)
        builder.add_box_collision(sapien.Pose([0, -opening_dir * hy, h / 2]),
                                 [hx + t, t, h / 2])
        builder.add_box_visual(sapien.Pose([0, -opening_dir * hy, h / 2]),
                               [hx + t, t, h / 2], material=gray)
        # Left wall
        builder.add_box_collision(sapien.Pose([-hx, 0, h / 2]),
                                 [t, hy, h / 2])
        builder.add_box_visual(sapien.Pose([-hx, 0, h / 2]),
                               [t, hy, h / 2], material=gray)
        # Right wall
        builder.add_box_collision(sapien.Pose([hx, 0, h / 2]),
                                 [t, hy, h / 2])
        builder.add_box_visual(sapien.Pose([hx, 0, h / 2]),
                               [t, hy, h / 2], material=gray)

        builder.initial_pose = sapien.Pose(p=[center_x, center_y, 0])
        return builder.build_static(name="u_fence")

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        self.obj = actors.build_cube(
            self.scene, half_size=self.cube_half_size,
            color=np.array([12, 42, 160, 255]) / 255,
            name="cube", body_type="dynamic",
            initial_pose=sapien.Pose(p=[0, 0, self.cube_half_size]))

        # Randomize fence opening direction and task type
        self._opening_dir = int(np.random.choice([-1, 1]))
        self._fence_center = np.array([0.05, 0.0])
        self.fence = self._build_u_fence(
            self._fence_center[0], self._fence_center[1], self._opening_dir)

        self.task_type = np.random.choice(["push_inside", "push_outside"])
        if self.task_type == "push_inside":
            self.task_instruction = "Push the cube into the enclosure."
        else:
            self.task_instruction = "Push the cube out of the enclosure."

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            q = [1, 0, 0, 0]
            hs = self.cube_half_size
            fc = self._fence_center
            od = self._opening_dir

            if self.task_type == "push_inside":
                # Cube outside, near opening
                cube_x = fc[0]
                cube_y = od * (self.fence_inner_half_y + 0.08)
            else:
                # Cube inside enclosure
                cube_x = fc[0]
                cube_y = -od * (self.fence_inner_half_y * 0.3)

            xyz = torch.zeros((b, 3))
            xyz[..., 0] = cube_x; xyz[..., 1] = cube_y; xyz[..., 2] = hs
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=q))

    def _is_inside_fence(self):
        """Check if cube center is inside the U-fence enclosure."""
        cube_pos = self.obj.pose.p
        fc = self._fence_center
        od = self._opening_dir
        hx = self.fence_inner_half_x
        hy = self.fence_inner_half_y

        # Inside = within x bounds AND within y bounds (from back wall to opening)
        in_x = torch.abs(cube_pos[..., 0] - fc[0]) < hx
        # y bounds: from back wall (-od*hy) to opening (+od*hy)
        if od > 0:
            in_y = (cube_pos[..., 1] > fc[1] - hy) & (cube_pos[..., 1] < fc[1] + hy)
        else:
            in_y = (cube_pos[..., 1] < fc[1] + hy) & (cube_pos[..., 1] > fc[1] - hy)
        on_table = cube_pos[..., 2] < self.cube_half_size + 15e-3
        return in_x & in_y & on_table

    def evaluate(self):
        is_inside = self._is_inside_fence()
        if self.task_type == "push_inside":
            success = is_inside
        else:
            success = ~is_inside & ((self.obj.pose.p[..., 2] > 0) & (self.obj.pose.p[..., 2] < self.cube_half_size + 15e-3))
        return {"success": success, "is_inside": is_inside}

    def _get_obs_extra(self, info: Dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(goal_pos=torch.tensor(self._fence_center, device=self.device),
                       obj_pose=self.obj.pose.raw_pose)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: Dict):
        tcp_push_pose = Pose.create_from_pq(
            p=self.obj.pose.p + torch.tensor([-self.cube_half_size - 0.005, 0, 0], device=self.device))
        tcp_to_push_dist = torch.linalg.norm(tcp_push_pose.p - self.agent.tcp.pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_push_dist)
        reward[info["success"]] = 4
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 4.0
