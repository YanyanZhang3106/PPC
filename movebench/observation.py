"""Accessors for MoveBench observations."""
from __future__ import annotations

import numpy as np


def to_numpy(x) -> np.ndarray:
    """Convert a tensor or array-like to a NumPy array on the CPU."""
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def camera_image(obs, camera: str) -> np.ndarray:
    """RGB image of a camera as ``uint8`` of shape ``(H, W, 3)``."""
    rgb = to_numpy(obs["sensor_data"][camera]["rgb"]).astype(np.uint8)
    return rgb[0] if rgb.ndim == 4 else rgb


def tcp_pose(obs) -> np.ndarray:
    """End-effector pose ``(x, y, z, qw, qx, qy, qz)``."""
    return to_numpy(obs["extra"]["tcp_pose"]).flatten()


def object_pose(obs) -> np.ndarray:
    """Pose of the target object ``(x, y, z, qw, qx, qy, qz)``."""
    return to_numpy(obs["extra"]["cube_pose"]).flatten()


def object_velocity(obs) -> np.ndarray:
    """Linear velocity of the target object in metres per second."""
    return to_numpy(obs["extra"].get("cube_velocity", np.zeros(3))).flatten()[:3]


def object_acceleration(obs) -> np.ndarray:
    """Linear acceleration of the target object in metres per second squared."""
    return to_numpy(obs["extra"].get("cube_acceleration", np.zeros(3))).flatten()[:3]


def proprioception(obs) -> np.ndarray:
    """Robot state used by the policies: position, rotation vector and gripper joint."""
    from scipy.spatial.transform import Rotation

    tcp = tcp_pose(obs)
    qpos = to_numpy(obs["agent"]["qpos"]).flatten()
    quat_xyzw = np.array([tcp[4], tcp[5], tcp[6], tcp[3]], dtype=np.float32)
    rotvec = Rotation.from_quat(quat_xyzw).as_rotvec().astype(np.float32)
    return np.concatenate([tcp[:3], rotvec, [qpos[6]]]).astype(np.float32)
