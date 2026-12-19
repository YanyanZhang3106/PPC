"""SmolVLA adapter (https://github.com/huggingface/lerobot)."""
from __future__ import annotations

import numpy as np
import torch

from .. import observation as O
from . import fit_chunk


class SmolVLAPolicy:
    """Fine-tuned SmolVLA policy.

    SmolVLA emits chunks of 50 actions, and PPC is run on the full chunk.

    Args:
        checkpoint: ``pretrained_model`` directory of the fine-tuned checkpoint.
        device: torch device.
        chunk_length: number of actions per chunk handed to PPC.
    """

    def __init__(self, checkpoint: str, device: str = "cuda:0", chunk_length: int = 50):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as _SmolVLAPolicy

        self.policy = _SmolVLAPolicy.from_pretrained(checkpoint).eval().to(device)
        self.policy.reset()
        self.preprocess, self.postprocess = make_pre_post_processors(
            policy_cfg=self.policy.config, pretrained_path=checkpoint)
        for parameter in self.policy.parameters():
            parameter.requires_grad = False
        self.chunk_length = chunk_length

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    @staticmethod
    def _image(obs, camera: str) -> torch.Tensor:
        rgb = O.to_numpy(obs["sensor_data"][camera]["rgb"]).astype(np.float32) / 255.0
        if rgb.ndim == 4:
            rgb = rgb[0]
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))

    @torch.inference_mode()
    def infer(self, obs, instruction: str) -> np.ndarray:
        inputs = {
            "observation.images.base_camera": self._image(obs, "base_camera"),
            "observation.images.hand_camera": self._image(obs, "hand_camera"),
            "observation.state": torch.from_numpy(O.proprioception(obs)),
            "task": instruction,
        }
        # Cameras the checkpoint was not trained with are left out on purpose:
        # the model masks missing cameras itself.
        batch = dict(self.preprocess(inputs))
        chunk = self.postprocess(self.policy.predict_action_chunk(batch))
        chunk = chunk.detach().cpu().numpy()
        if chunk.ndim == 2:
            chunk = chunk[None]
        chunk = fit_chunk(chunk, self.chunk_length)
        arm = chunk[:, :, :6].astype(np.float32)
        gripper = chunk[:, :, 6:7].astype(np.float32)
        return np.concatenate([arm[0], gripper[0]], axis=-1).astype(np.float32)
