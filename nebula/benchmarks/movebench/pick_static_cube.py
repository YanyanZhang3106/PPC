"""
MoveBench: Pick Static Cube environment for xArm6.

A cube sits stationary on the table.
The robot must approach, grasp, and lift the cube.

This is the static baseline for MoveBench — same setup as PickMovingCube
but with zero cube speed.
"""

from nebula.utils.registration import register_env
from nebula.benchmarks.movebench.pick_moving_cube import PickMovingCubeXArm6Env


@register_env("MoveBench-PickStaticCube-v0", max_episode_steps=200)
class PickStaticCubeXArm6Env(PickMovingCubeXArm6Env):
    """Static cube pick task. Inherits PickMovingCube with speed=0."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.0)
        kwargs.setdefault("cube_speed_max", 0.0)
        super().__init__(*args, **kwargs)
