"""
Speed-binned variants of PickMovingCube for MoveBench.

Non-overlapping bins:

  Easy   : 1-2 cm/s
  Medium : 2-4 cm/s
  Hard   : 4-8 cm/s

The cube moves in a fixed random direction at constant speed, without bouncing.
Camera, scene and robot configs are inherited unchanged from PickMovingCubeXArm6Env.
"""

from nebula.benchmarks.movebench.pick_moving_cube import PickMovingCubeXArm6Env
from nebula.utils.registration import register_env


@register_env("MoveBench-PickMovingCubeEasy-v0", max_episode_steps=200)
class PickMovingCubeEasyXArm6Env(PickMovingCubeXArm6Env):
    """1-2 cm/s uniform random speed, one fixed direction per episode."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.01)
        kwargs.setdefault("cube_speed_max", 0.02)
        super().__init__(*args, **kwargs)


@register_env("MoveBench-PickMovingCubeMedium-v0", max_episode_steps=200)
class PickMovingCubeMediumXArm6Env(PickMovingCubeXArm6Env):
    """2-4 cm/s uniform random speed, one fixed direction per episode."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.02)
        kwargs.setdefault("cube_speed_max", 0.04)
        super().__init__(*args, **kwargs)


@register_env("MoveBench-PickMovingCubeHard-v0", max_episode_steps=200)
class PickMovingCubeHardXArm6Env(PickMovingCubeXArm6Env):
    """4-8 cm/s uniform random speed, one fixed direction per episode."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.04)
        kwargs.setdefault("cube_speed_max", 0.08)
        super().__init__(*args, **kwargs)
