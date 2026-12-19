"""GR00T N1.6 adapter (https://github.com/NVIDIA/Isaac-GR00T)."""
from __future__ import annotations

import numpy as np
import torch

from .. import observation as O


class GR00TPolicy:
    """Fine-tuned GR00T N1.6 policy.

    Args:
        checkpoint: directory of the fine-tuned checkpoint.
        device: torch device.
        chunk_length: unused, GR00T emits chunks of 16 actions.
    """

    def __init__(self, checkpoint: str, device: str = "cuda:0", chunk_length: int = 16):
        import gr00t.model  # noqa: F401
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        self.policy = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=checkpoint, device=device)
        self.policy.model.eval()
        for parameter in self.policy.model.parameters():
            parameter.requires_grad = False

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def infer(self, obs, instruction: str) -> np.ndarray:
        state = O.proprioception(obs)
        inputs = {
            "video": {
                "base_camera": O.camera_image(obs, "base_camera")[None, None],
                "hand_camera": O.camera_image(obs, "hand_camera")[None, None],
            },
            "state": {
                "single_arm": state[:6][None, None],
                "gripper": state[6:7][None, None],
            },
            "language": {"annotation.human.task_description": [[instruction]]},
        }
        with torch.no_grad():
            output = self.policy.get_action(inputs)
        actions = output[0] if isinstance(output, tuple) else output
        arm = O.to_numpy(actions["action.single_arm" if "action.single_arm" in actions else "single_arm"])
        gripper = O.to_numpy(actions["action.gripper" if "action.gripper" in actions else "gripper"])
        if arm.ndim == 3:
            arm = arm[0]
        if gripper.ndim == 3:
            gripper = gripper[0]
        if gripper.ndim == 1:
            gripper = gripper[:, None]
        return np.concatenate([arm, gripper], axis=-1).astype(np.float32)
