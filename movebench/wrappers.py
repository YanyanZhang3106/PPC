"""Environment wrappers."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .tasks import CONTROL_DT

_VELOCITY_EPS = 1e-6
# A displacement above this within one control step cannot come from continuous
# motion (1 m/s is 5 cm per step), so the object was moved discontinuously.
_JUMP_THRESHOLD = 0.04


class VelocityConsistentPose(gym.Wrapper):
    """Report an object position whose step-to-step difference equals its velocity.

    Differencing two consecutive positions is noisy when the object moves very
    slowly, because the displacement per control step approaches the numerical
    resolution of the pose.  This wrapper replaces the position in
    ``obs["extra"]["cube_pose"]`` by the previous reported position advanced
    with the physical velocity of the object.  When the real position jumps
    away from that track, the real position is reported, so a discontinuous
    move stays visible.
    """

    def __init__(self, env):
        super().__init__(env)
        self._pose = None

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        obs = result[0] if isinstance(result, tuple) else result
        self._pose = self._read_pose(obs)
        return result

    def step(self, action):
        out = self.env.step(action)
        obs = out[0]
        velocity = self._read_velocity(obs)
        speed = float(np.linalg.norm(velocity))
        real_pose = self._read_pose(obs)

        jumped = False
        if self._pose is not None:
            jumped = float(np.linalg.norm(real_pose[:3] - self._pose[:3])) > _JUMP_THRESHOLD

        if jumped:
            self._pose = real_pose.copy()
        elif speed > _VELOCITY_EPS and self._pose is not None:
            position = self._pose[:3] + velocity * CONTROL_DT
            self._pose = real_pose.copy()
            self._pose[:3] = position
        else:
            self._pose = real_pose.copy()

        self._write_pose(obs, self._pose)
        return out if not isinstance(out, tuple) else (obs, *out[1:])

    @staticmethod
    def _read_pose(obs):
        pose = obs["extra"]["cube_pose"]
        if hasattr(pose, "cpu"):
            pose = pose.cpu().numpy()
        return np.asarray(pose, dtype=np.float64).flatten()

    @staticmethod
    def _read_velocity(obs):
        velocity = obs["extra"].get("cube_velocity", np.zeros(3))
        if hasattr(velocity, "cpu"):
            velocity = velocity.cpu().numpy()
        return np.asarray(velocity, dtype=np.float64).flatten()[:3]

    @staticmethod
    def _write_pose(obs, new_pose):
        pose = obs["extra"]["cube_pose"]
        if hasattr(pose, "cpu"):
            values = pose.cpu().numpy().flatten()
            values[:len(new_pose)] = new_pose
            obs["extra"]["cube_pose"] = type(pose)(values.reshape(pose.shape).astype("float32"))
        else:
            values = np.asarray(pose, dtype=np.float64).flatten()
            values[:len(new_pose)] = new_pose
            obs["extra"]["cube_pose"] = values.reshape(np.asarray(pose).shape).astype(np.float32)
