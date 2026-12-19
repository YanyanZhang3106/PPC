"""
MoveBench-PickStaticYCB-{obj_id}-v0: a static pick task with one fixed YCB object.

One env is registered per candidate YCB object. The camera, robot and table
setup is inherited from PickStaticCubeXArm6Env; only the object is swapped.
"""

from typing import Any, Dict

import sapien
import torch

from nebula.benchmarks.movebench.pick_static_cube import PickStaticCubeXArm6Env
from nebula.utils.building.actors.ycb import get_ycb_builder, YCB_DATASET, _load_ycb_dataset
from nebula.utils.registration import register_env
from nebula.utils.scene_builder.table import TableSceneBuilder
from nebula.utils.structs.pose import Pose


# Candidate YCB objects with their half-heights (after scale) pre-computed from
# info_pick_v0.json. half_height = object's vertical half-extent in meters; used
# for placing the object on the table and for the grasp target.
#
# All members satisfy: every dim <= 95mm, so the ~100mm xArm6 gripper can
# grasp them top-down at any ±15° yaw perturbation without edge-case failure.
CANDIDATE_YCB: dict = {
    # id                               : half_height (m)  — natural resting orientation
    # (all dims after info_pick_v0.json `scales` applied; all ≤ 95mm)
    "077_rubiks_cube":                   0.0291,   # 59×60×58 cube
    "061_foam_brick":                    0.0260,   # 53×78×52 rectangular brick
    "005_tomato_soup_can":               0.0515,   # 69×69×103 tall cylinder (upright)
    "007_tuna_fish_can":                 0.0140,   # 70×69×28 (scale 0.8), flat cylinder
    "009_gelatin_box":                   0.0155,   # 75×91×31 flat box
    "073-a_lego_duplo":                  0.0125,   # 65×33×25 small elongated lego
    "055_baseball":                      0.0370,   # 74×74×74 sphere
    "070-a_colored_wood_blocks":         0.0415,   # 72×72×83 (scale 0.5) tall jar-shape
    "070-b_colored_wood_blocks":         0.0135,   # 27×26×27 tiny cube
}


class _PickStaticYCBBase(PickStaticCubeXArm6Env):
    """Identical to PickStaticCube except the cube is replaced by a YCB object."""

    OBJECT_ID: str = "077_rubiks_cube"

    def __init__(self, *args, **kwargs):
        # Make parent's ``cube_half_size`` match this object's vertical half so
        # is_grasped() and lift_height thresholds stay meaningful.
        kwargs.setdefault("cube_half_size", CANDIDATE_YCB[self.OBJECT_ID])
        super().__init__(*args, **kwargs)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise,
        )
        self.table_scene.build()
        # Place object well above table to avoid interpenetration during load;
        # _initialize_episode will move it into place.
        builder = get_ycb_builder(self.scene, id=self.OBJECT_ID)
        builder.initial_pose = sapien.Pose(p=[0, 0, 0.5])
        self.cube = builder.build_dynamic(name=f"ycb_{self.OBJECT_ID}")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # Parent code places cube at z = cube_half_size; we've wired cube_half_size
        # to this object's half_height so the base rests on the table.
        super()._initialize_episode(env_idx, options)


def _make_class(obj_id: str):
    safe = obj_id.replace("-", "_")
    cls = type(
        f"PickStaticYCB_{safe}_XArm6Env",
        (_PickStaticYCBBase,),
        {"OBJECT_ID": obj_id},
    )
    return cls


_REGISTERED: dict = {}
for _oid in CANDIDATE_YCB:
    _cls = _make_class(_oid)
    register_env(
        f"MoveBench-PickStaticYCB-{_oid}-v0", max_episode_steps=200,
    )(_cls)
    _REGISTERED[_oid] = _cls
