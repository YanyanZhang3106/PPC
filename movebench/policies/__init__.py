"""Adapters that expose fine-tuned VLA policies to the MoveBench evaluation loop.

An adapter has two methods::

    reset()                              # called at the start of every episode
    infer(obs, instruction) -> ndarray   # action chunk of shape (T, 7)

The seven action dimensions are six end-effector deltas and one gripper command.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class PolicySpec:
    """How a policy is loaded and evaluated.

    Attributes:
        target: ``module:Class`` of the adapter.
        chunk_length: ``T``, the number of actions per chunk handed to PPC.
        velocity_consistent_pose: evaluate with
            :class:`movebench.wrappers.VelocityConsistentPose`.
        kwargs: extra arguments of the adapter.
    """

    target: str
    chunk_length: int
    velocity_consistent_pose: bool = False
    kwargs: dict = field(default_factory=dict)


POLICIES = {
    "gr00t": PolicySpec("movebench.policies.gr00t:GR00TPolicy", chunk_length=16),
    "pi0": PolicySpec("movebench.policies.openpi:OpenPIPolicy", chunk_length=16,
                      kwargs={"config_name": "pi0_movebench"}),
    "pi05": PolicySpec("movebench.policies.openpi:OpenPIPolicy", chunk_length=16,
                       kwargs={"config_name": "pi05_movebench"}),
    "smolvla": PolicySpec("movebench.policies.smolvla:SmolVLAPolicy", chunk_length=50,
                          velocity_consistent_pose=True),
}


def load_policy(name: str, checkpoint: str, device: str = "cuda:0"):
    """Instantiate the adapter of a registered policy."""
    spec = POLICIES[name]
    module_name, class_name = spec.target.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(checkpoint, device=device, chunk_length=spec.chunk_length, **spec.kwargs)


def fit_chunk(chunk, chunk_length: int):
    """Cut or pad (by repeating the last action) a ``(B, T', D)`` chunk to ``chunk_length``."""
    import numpy as np

    current = chunk.shape[1]
    if current < chunk_length:
        last = chunk[:, -1:, :]
        chunk = np.concatenate([chunk, np.repeat(last, chunk_length - current, axis=1)], axis=1)
    elif current > chunk_length:
        chunk = chunk[:, :chunk_length, :]
    return chunk
