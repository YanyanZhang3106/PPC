"""
MoveBench tasks with a randomly sampled YCB object.

One env id is registered per motion regime. At every reset the env samples an
object from CANDIDATE_YCB, or takes the one given by
`options={"object_id": "<id>"}`. `current_object_id` and `current_object_name`
expose the choice; the name is used to build the language instruction
"Pick up the {name}.". `cube_half_size` is set to the half-height of the
object so that the grasp and lift thresholds of the parent env stay valid.

Registered env ids:
    MoveBench-PickStaticYCBRandom-v0
    MoveBench-PickMovingYCBEasyRandom-v0            (speed 1-2 cm/s)
    MoveBench-PickMovingYCBMediumRandom-v0          (speed 2-4 cm/s)
    MoveBench-PickMovingYCBHardRandom-v0            (speed 4-8 cm/s)
    MoveBench-PickAcceleratingYCBEasyRandom-v0      (acceleration 2-3 cm/s^2)
    MoveBench-PickAcceleratingYCBMediumRandom-v0    (acceleration 3-5 cm/s^2)
    MoveBench-PickAcceleratingYCBHardRandom-v0      (acceleration 5-9 cm/s^2)
    MoveBench-PickRandomWalkYCBRandom-v0
    MoveBench-PickStopAndGoYCBRandom-v0
    MoveBench-PickTeleportingYCBRandom-v0
"""

from __future__ import annotations

from typing import Type

import numpy as np
import sapien
import torch

from nebula.benchmarks.movebench.pick_accelerating_cube import PickAcceleratingCubeXArm6Env
from nebula.benchmarks.movebench.pick_accelerating_cube_bins import (
    PickAcceleratingCubeEasyXArm6Env,
    PickAcceleratingCubeHardXArm6Env,
)
from nebula.benchmarks.movebench.pick_moving_cube_bins import (
    PickMovingCubeEasyXArm6Env,
    PickMovingCubeHardXArm6Env,
    PickMovingCubeMediumXArm6Env,
)
from nebula.benchmarks.movebench.pick_random_walk_cube import PickRandomWalkCubeXArm6Env
from nebula.benchmarks.movebench.pick_static_cube import PickStaticCubeXArm6Env
from nebula.benchmarks.movebench.pick_static_ycb import CANDIDATE_YCB
from nebula.benchmarks.movebench.pick_stop_and_go_cube import PickStopAndGoCubeXArm6Env
from nebula.benchmarks.movebench.pick_teleporting_cube import PickTeleportingCubeXArm6Env
from nebula.utils.building.actors.ycb import get_ycb_builder
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs.pose import Pose as NebulaPose


# Human-readable names for "Pick up the {name}." instruction.
# Must align with `CANDIDATE_YCB` in pick_static_ycb.py (same keys).
OBJECT_NAME_MAP: dict[str, str] = {
    "077_rubiks_cube":              "rubik's cube",
    "061_foam_brick":               "foam brick",
    "005_tomato_soup_can":          "tomato soup can",
    "007_tuna_fish_can":            "tuna fish can",
    "009_gelatin_box":              "gelatin box",
    "073-a_lego_duplo":             "lego brick",
    "055_baseball":                 "baseball",
    "070-a_colored_wood_blocks":    "jar",                  # YCB mesh looks like a jar (scale 0.5 → 72×72×83)
    "070-b_colored_wood_blocks":    "wood block",
}


# ---------------------------------------------------------------------------
# Orientation override + yaw perturbation
# ---------------------------------------------------------------------------
# (base_quat_wxyz, half_height_after_base):
#   base_quat : applied to the YCB mesh before the per-episode yaw; used to
#               rotate normally-upright objects onto a graspable resting face
#               (e.g. a box that is too tall to grasp standing up)
#   half_h    : vertical half-extent in the laid-down orientation, wired into
#               cube_half_size for the shared approach/grasp/lift thresholds
#
# Identity-quat objects keep their YCB default orientation and use the
# half_height given in CANDIDATE_YCB.
_SQRT2_2 = float(np.sqrt(2) / 2)
# Only needed for objects whose YCB-canonical orientation is not a graspable
# resting pose (e.g., tall boxes that must be laid flat). Every object in
# CANDIDATE_YCB can be grasped at identity + per-episode yaw, so the table
# is empty.
ORIENTATION_OVERRIDE: dict[str, tuple[tuple, float]] = {}

# Per-episode yaw perturbation around world-Z (applied AFTER base quat).
# Kept small so top-down grasp stays feasible without gripper rotation:
# gripper finger opening tolerates <= ~20° misalignment reliably.
YAW_PERTURB_HALF = float(np.pi / 12)   # ±15°


def _pick_object_id(options: dict | None) -> str:
    """Honour options.object_id if provided, else sample uniformly."""
    if isinstance(options, dict):
        oid = options.get("object_id")
        if oid is not None:
            assert oid in CANDIDATE_YCB, f"unknown object_id: {oid}"
            return oid
    return str(np.random.choice(list(CANDIDATE_YCB.keys())))


def _yaw_quat_wxyz(theta: float) -> np.ndarray:
    """Quaternion (w,x,y,z) for rotation theta around world Z."""
    return np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)], dtype=np.float32)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 ⊗ q2, both (w,x,y,z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float32)


def _load_scene_random_ycb(self, options: dict) -> None:
    """Drop-in replacement for base env's `_load_scene` that swaps the cube
    for a random YCB object and records orientation metadata for the
    subsequent `_init_ep_with_yaw` hook."""
    self.table_scene = TableSceneBuilder(
        env=self, robot_init_qpos_noise=self.robot_init_qpos_noise,
    )
    self.table_scene.build()

    obj_id = _pick_object_id(options)
    self.current_object_id = obj_id
    self.current_object_name = OBJECT_NAME_MAP[obj_id]

    override = ORIENTATION_OVERRIDE.get(obj_id)
    if override is not None:
        base_q, half_h = override
        self._ycb_base_quat = np.asarray(base_q, dtype=np.float32)
        self.cube_half_size = half_h
    else:
        self._ycb_base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.cube_half_size = CANDIDATE_YCB[obj_id]

    builder = get_ycb_builder(self.scene, id=obj_id)
    builder.initial_pose = sapien.Pose(p=[0, 0, 0.5])
    self.cube = builder.build_dynamic(name=f"ycb_random_{obj_id}")


def _init_ep_with_yaw(self, env_idx, options: dict):
    """Wrap the parent env's `_initialize_episode` to inject per-episode
    yaw perturbation and object-specific base orientation."""
    # Parent sets position + velocity + phase schedules.
    base_class = type(self).__mro__[1]
    base_class._initialize_episode(self, env_idx, options)

    # Apply orientation override (base quat) + random yaw around world Z.
    with torch.device(self.device):
        b = int(len(env_idx))
        base_q = self._ycb_base_quat
        yaws = np.random.uniform(-YAW_PERTURB_HALF, YAW_PERTURB_HALF, size=b).astype(np.float32)
        # Per-sample final quaternion = q_yaw * q_base (in world frame).
        quats_np = np.stack(
            [_quat_mul_wxyz(_yaw_quat_wxyz(float(y)), base_q) for y in yaws],
            axis=0,
        )
        quats = torch.tensor(quats_np, device=self.device, dtype=torch.float32)

        cur_pos = self.cube.pose.p.clone()
        # Make sure z sits on the table with the new half_height.
        cur_pos[:, 2] = self.cube_half_size

        self.cube.set_pose(NebulaPose.create_from_pq(p=cur_pos, q=quats))
        self._current_object_yaws = yaws  # exposed for diagnostics


def _make_random_class(prefix: str, base: Type) -> Type:
    cls = type(
        f"{prefix}_XArm6Env",
        (base,),
        {
            "_load_scene":        _load_scene_random_ycb,
            "_initialize_episode": _init_ep_with_yaw,
            "current_object_id":   None,
            "current_object_name": None,
        },
    )
    return cls


_FAMILIES: list[tuple[str, Type]] = [
    ("PickStaticYCBRandom",        PickStaticCubeXArm6Env),
    ("PickMovingYCBEasyRandom",    PickMovingCubeEasyXArm6Env),
    ("PickMovingYCBMediumRandom",  PickMovingCubeMediumXArm6Env),
    ("PickMovingYCBHardRandom",    PickMovingCubeHardXArm6Env),
    ("PickAcceleratingYCBEasyRandom", PickAcceleratingCubeEasyXArm6Env),
    ("PickAcceleratingYCBRandom",  PickAcceleratingCubeXArm6Env),
    ("PickAcceleratingYCBMediumRandom", PickAcceleratingCubeXArm6Env),
    ("PickAcceleratingYCBHardRandom", PickAcceleratingCubeHardXArm6Env),
    ("PickRandomWalkYCBRandom",    PickRandomWalkCubeXArm6Env),
    ("PickStopAndGoYCBRandom",     PickStopAndGoCubeXArm6Env),
    ("PickTeleportingYCBRandom",   PickTeleportingCubeXArm6Env),
]

REGISTERED: dict[str, Type] = {}
for _prefix, _base in _FAMILIES:
    _cls = _make_random_class(_prefix, _base)
    _env_id = f"MoveBench-{_prefix}-v0"
    register_env(_env_id, max_episode_steps=200)(_cls)
    REGISTERED[_env_id] = _cls


__all__ = ["REGISTERED", "OBJECT_NAME_MAP", "CANDIDATE_YCB"]
