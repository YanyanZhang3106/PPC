from typing import Any, Dict, Union
import os

import numpy as np
import sapien
import torch
import trimesh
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


# ============================================================
# Mesh-based shape builders using trimesh + .obj export
# ============================================================

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets", "shape_hard")
os.makedirs(ASSETS_DIR, exist_ok=True)


def _export_mesh(mesh, name, color_rgb):
    """Export trimesh to .obj with material, return path."""
    obj_path = os.path.join(ASSETS_DIR, f"{name}.obj")
    mtl_path = os.path.join(ASSETS_DIR, f"{name}.mtl")
    if not os.path.exists(obj_path):
        mesh.export(obj_path)
        r, g, b = [c / 255.0 for c in color_rgb[:3]]
        with open(mtl_path, 'w') as f:
            f.write(f"newmtl {name}_mat\n")
            f.write(f"Ka {r} {g} {b}\n")
            f.write(f"Kd {r} {g} {b}\n")
            f.write("Ks 0.3 0.3 0.3\nNs 50.0\nd 1.0\n")
        with open(obj_path, 'r') as f:
            content = f.read()
        with open(obj_path, 'w') as f:
            f.write(f"mtllib {name}.mtl\nusemtl {name}_mat\n")
            f.write(content)
    return obj_path


def _build_from_mesh(scene, obj_path, name, half_size):
    """Build actor from .obj mesh file."""
    builder = scene.create_actor_builder()
    builder.add_convex_collision_from_file(obj_path)
    builder.add_visual_from_file(obj_path)
    builder.initial_pose = sapien.Pose(p=[0, 0, half_size])
    return builder.build(name=name), half_size


def _make_rounded_cube_mesh(half_size, edge_radius):
    """Create a rounded cube (superellipsoid) mesh.
    n=4 gives visible rounding, n=2 is sphere, n→∞ is cube."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)  # unit sphere
    verts = sphere.vertices.copy()
    n = 4.0  # squareness: higher = more cube-like
    for i in range(3):
        verts[:, i] = np.sign(verts[:, i]) * (np.abs(verts[:, i]) ** (2.0 / n)) * half_size
    mesh = trimesh.Trimesh(vertices=verts, faces=sphere.faces)
    mesh.fix_normals()
    return mesh


def _make_ellipsoid_mesh(half_size, squash_axis, squash_ratio):
    """Create an ellipsoid by scaling a sphere along one axis."""
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=half_size)
    verts = sphere.vertices.copy()
    verts[:, squash_axis] *= squash_ratio
    mesh = trimesh.Trimesh(vertices=verts, faces=sphere.faces)
    mesh.fix_normals()
    return mesh


def _make_chamfered_cube_mesh(half_size, chamfer):
    """Create a cube with beveled/chamfered edges."""
    # Start with cube vertices, cut corners
    s = half_size
    c = chamfer  # how much to cut
    # 24 vertices (each original 8 corners becomes 3 vertices)
    verts = []
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            for sz in [-1, 1]:
                # Each corner generates 3 vertices (one per adjacent face)
                verts.append([sx * s, sy * (s - c), sz * (s - c)])
                verts.append([sx * (s - c), sy * s, sz * (s - c)])
                verts.append([sx * (s - c), sy * (s - c), sz * s])
    verts = np.array(verts)
    mesh = trimesh.convex.convex_hull(verts)
    mesh.fix_normals()
    return mesh


def _make_cylinder_mesh(radius, height):
    """Create a cylinder mesh."""
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    return mesh


def _make_cone_mesh(radius, height):
    """Create a cone mesh, centered at origin (base at -h/2, apex at +h/2)."""
    mesh = trimesh.creation.cone(radius=radius, height=height, sections=32)
    # trimesh cone: base at z=0, apex at z=h. Center it.
    mesh.vertices[:, 2] -= height / 2
    mesh.fix_normals()
    return mesh


# ============================================================
# Shape builder functions (each returns actor, z_offset)
# ============================================================

def _build_cube(scene, half_size, color, name):
    a = actors.build_cube(scene, half_size=half_size, color=color, name=name,
        body_type="dynamic", initial_pose=Pose.create_from_pq(p=[0, 0, half_size], q=[1, 0, 0, 0]))
    return a, half_size


def _build_rounded_cube(scene, half_size, color, name):
    color_rgb = (np.array(color[:3]) * 255).astype(int)
    mesh = _make_rounded_cube_mesh(half_size, edge_radius=half_size * 0.35)
    obj_path = _export_mesh(mesh, f"rounded_cube_{int(half_size*1000)}", color_rgb)
    return _build_from_mesh(scene, obj_path, name, half_size)


def _build_chamfered_cube(scene, half_size, color, name):
    color_rgb = (np.array(color[:3]) * 255).astype(int)
    mesh = _make_chamfered_cube_mesh(half_size, chamfer=half_size * 0.3)
    obj_path = _export_mesh(mesh, f"chamfered_cube_{int(half_size*1000)}", color_rgb)
    return _build_from_mesh(scene, obj_path, name, half_size)


def _build_sphere(scene, half_size, color, name):
    a = actors.build_sphere(scene, radius=half_size, color=color, name=name,
        body_type="dynamic", initial_pose=Pose.create_from_pq(p=[0, 0, half_size], q=[1, 0, 0, 0]))
    return a, half_size


def _build_ellipsoid(scene, half_size, color, name):
    """Slightly squashed sphere along z-axis — sits flat, stable on table."""
    color_rgb = (np.array(color[:3]) * 255).astype(int)
    axis = 2  # always squash z so it sits flat and doesn't topple
    ratio = np.random.uniform(0.70, 0.80)
    mesh = _make_ellipsoid_mesh(half_size, axis, ratio)
    tag = f"ellipsoid_{int(half_size*1000)}_{int(ratio*100)}"
    obj_path = _export_mesh(mesh, tag, color_rgb)
    z_offset = half_size * ratio  # squashed height
    return _build_from_mesh(scene, obj_path, name, z_offset)


def _build_cylinder(scene, half_size, color, name):
    r = half_size
    hl = half_size  # height = 2*hs = diameter
    a = actors.build_cylinder(scene, radius=r, half_length=hl, color=color, name=name,
        body_type="dynamic", initial_pose=Pose.create_from_pq(p=[0, 0, r], q=[1, 0, 0, 0]))
    return a, r


def _build_cone(scene, half_size, color, name):
    """Cone — similar to cylinder but tapered. Same base radius and height as cylinder."""
    color_rgb = (np.array(color[:3]) * 255).astype(int)
    r = half_size  # same base radius as cylinder for fair comparison
    h = half_size * 2  # height = diameter, similar to cylinder
    mesh = _make_cone_mesh(r, h)
    obj_path = _export_mesh(mesh, f"cone_{int(half_size*1000)}", color_rgb)
    return _build_from_mesh(scene, obj_path, name, h / 2)


def _build_capsule(scene, half_size, color, name):
    """Capsule with same radius and half_length as cylinder for fair comparison."""
    builder = scene.create_actor_builder()
    mat = sapien.render.RenderMaterial(base_color=color)
    r = half_size
    hl = half_size  # same as cylinder
    builder.add_capsule_collision(radius=r, half_length=hl)
    builder.add_capsule_visual(radius=r, half_length=hl, material=mat)
    builder.initial_pose = sapien.Pose(p=[0, 0, r])
    return builder.build(name=name), r


# ============================================================
# Very-similar shape pairs for hard difficulty
# ============================================================

HARD_SHAPE_PAIRS = [
    # cube vs rounded cube (smooth corners)
    ("cube",          _build_cube,          "rounded cube",   _build_rounded_cube),
    ("rounded cube",  _build_rounded_cube,  "cube",           _build_cube),
    # cube vs chamfered cube (beveled edges)
    ("cube",          _build_cube,          "chamfered cube", _build_chamfered_cube),
    ("chamfered cube",_build_chamfered_cube,"cube",           _build_cube),
    # sphere vs ellipsoid (slightly squashed)
    ("sphere",        _build_sphere,        "ellipsoid",      _build_ellipsoid),
    ("ellipsoid",     _build_ellipsoid,     "sphere",         _build_sphere),
    # cylinder vs capsule (flat ends vs rounded ends)
    ("cylinder",      _build_cylinder,      "capsule",        _build_capsule),
    ("capsule",       _build_capsule,       "cylinder",       _build_cylinder),
    # cylinder vs cone (uniform vs tapered)
    ("cylinder",      _build_cylinder,      "cone",           _build_cone),
    ("cone",          _build_cone,          "cylinder",       _build_cylinder),
]


@register_env("Perception-Shape-Hard", max_episode_steps=50)
class PerceptionShapeHardEnv(BaseEnv):
    """
    Pick the target from two objects with very similar shapes.
    Uses trimesh-generated meshes for accurate visual representation.
    Pairs: cube/rounded-cube, cube/chamfered-cube, sphere/ellipsoid,
    cylinder/capsule, cylinder/cone.
    """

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

        idx = np.random.randint(0, len(HARD_SHAPE_PAIRS))
        t_name, t_fn, d_name, d_fn = HARD_SHAPE_PAIRS[idx]

        self.target_obj, self._target_z = t_fn(self.scene, hs, color, "target_obj")
        self.distractor_obj, self._distractor_z = d_fn(self.scene, hs, color, "distractor_obj")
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
