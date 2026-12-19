"""openpi policy transforms for MoveBench.

Copy this file to ``openpi/src/openpi/policies/movebench_policy.py``.

Features of the dataset:

    observation.images.base_camera   image (512, 512, 3) uint8
    observation.images.hand_camera   image (512, 512, 3) uint8
    observation.state                float32 [7]   (x, y, z, rx, ry, rz, gripper)
    action                           float32 [7]   (dx, dy, dz, drx, dry, drz, gripper)

LeRobot delivers images as float32 (C, H, W) in [0, 1].  They are converted
back to uint8 (H, W, C) for the openpi model.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_movebench_example() -> dict:
    """Creates a random input example for the MoveBench policy."""
    return {
        "observation/state": np.random.rand(7).astype(np.float32),
        "observation/image": np.random.randint(256, size=(512, 512, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(512, 512, 3), dtype=np.uint8),
        "prompt": "Pick up the rubik's cube.",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class MoveBenchInputs(transforms.DataTransformFn):
    """Maps the features of the dataset to the inputs of the openpi model."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class MoveBenchOutputs(transforms.DataTransformFn):
    """Cuts the padded actions of the model back to the seven action dimensions."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :7])}
