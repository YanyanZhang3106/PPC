"""
Acceleration-binned variants of PickAcceleratingCube for MoveBench.

The three bins differ only in the magnitude of the acceleration. The initial
speed range is the same, so differences between the levels come from the
acceleration alone.

  Easy   : v0 in [2, 3] cm/s, acceleration in [2, 3] cm/s^2
  Medium : v0 in [2, 3] cm/s, acceleration in [3, 5] cm/s^2
  Hard   : v0 in [2, 3] cm/s, acceleration in [5, 9] cm/s^2

Camera, scene and robot configs are inherited unchanged from PickAcceleratingCubeXArm6Env.
"""

from nebula.benchmarks.movebench.pick_accelerating_cube import PickAcceleratingCubeXArm6Env
from nebula.utils.registration import register_env


@register_env("MoveBench-PickAcceleratingCubeEasy-v0", max_episode_steps=200)
class PickAcceleratingCubeEasyXArm6Env(PickAcceleratingCubeXArm6Env):
    """v0 ∈ [2, 3] cm/s, accel ∈ [2, 3] cm/s²."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.02)
        kwargs.setdefault("cube_speed_max", 0.03)
        kwargs.setdefault("cube_accel_min", 0.02)
        kwargs.setdefault("cube_accel_max", 0.03)
        super().__init__(*args, **kwargs)


@register_env("MoveBench-PickAcceleratingCubeMedium-v0", max_episode_steps=200)
class PickAcceleratingCubeMediumXArm6Env(PickAcceleratingCubeXArm6Env):
    """v0 ∈ [2, 3] cm/s, accel ∈ [3, 5] cm/s²."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.02)
        kwargs.setdefault("cube_speed_max", 0.03)
        kwargs.setdefault("cube_accel_min", 0.03)
        kwargs.setdefault("cube_accel_max", 0.05)
        super().__init__(*args, **kwargs)


@register_env("MoveBench-PickAcceleratingCubeHard-v0", max_episode_steps=200)
class PickAcceleratingCubeHardXArm6Env(PickAcceleratingCubeXArm6Env):
    """v0 ∈ [2, 3] cm/s, accel ∈ [5, 9] cm/s²."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("cube_speed_min", 0.02)
        kwargs.setdefault("cube_speed_max", 0.03)
        kwargs.setdefault("cube_accel_min", 0.05)
        kwargs.setdefault("cube_accel_max", 0.09)
        super().__init__(*args, **kwargs)
