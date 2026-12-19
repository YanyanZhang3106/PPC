"""pi0 and pi0.5 adapter (https://github.com/Physical-Intelligence/openpi).

The openpi training configs ``pi0_movebench`` and ``pi05_movebench`` must be
registered, see ``finetune/openpi``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import observation as O
from . import fit_chunk


class OpenPIPolicy:
    """Fine-tuned pi0 or pi0.5 policy served through openpi.

    Args:
        checkpoint: directory of the fine-tuned checkpoint.
        device: unused, openpi selects the device.
        chunk_length: number of actions per chunk handed to PPC.
        config_name: name of the openpi training config of the checkpoint.
    """

    def __init__(self, checkpoint: str, device: str = "cuda:0", chunk_length: int = 16,
                 config_name: str = "pi05_movebench"):
        from openpi.policies import policy_config
        from openpi.shared import normalize
        from openpi.training import config as training_config

        # The normalization statistics are stored in the checkpoint under the
        # id of the training dataset.  They are looked up by file name so that
        # the checkpoint loads whatever that id was.
        stats_files = sorted(Path(checkpoint, "assets").rglob("norm_stats.json"))
        norm_stats = normalize.load(stats_files[0].parent) if stats_files else None

        self.policy = policy_config.create_trained_policy(
            training_config.get_config(config_name), str(checkpoint), norm_stats=norm_stats)
        self.chunk_length = chunk_length

    def reset(self) -> None:
        pass

    def infer(self, obs, instruction: str) -> np.ndarray:
        inputs = {
            "observation/image": O.camera_image(obs, "base_camera"),
            "observation/wrist_image": O.camera_image(obs, "hand_camera"),
            "observation/state": O.proprioception(obs),
            "prompt": instruction,
        }
        chunk = np.asarray(self.policy.infer(inputs)["actions"])
        if chunk.ndim == 2:
            chunk = chunk[None]
        chunk = fit_chunk(chunk, self.chunk_length)
        arm = chunk[:, :, :6].astype(np.float32)
        gripper = chunk[:, :, 6:7].astype(np.float32)
        return np.concatenate([arm[0], gripper[0]], axis=-1).astype(np.float32)
