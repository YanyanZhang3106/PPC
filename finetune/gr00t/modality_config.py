"""GR00T N1.6 modality config for MoveBench (xArm6, end-effector delta control).

Pass this file to the GR00T fine-tuning script with ``--modality-config-path``
and ``--embodiment-tag NEW_EMBODIMENT``.

State:  single_arm (x, y, z, rx, ry, rz) and gripper
Action: single_arm (dx, dy, dz, drx, dry, drz) and gripper (binary)

The arm action is normalized by mean and standard deviation.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

movebench_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["base_camera", "hand_camera"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["single_arm", "gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),
        modality_keys=["single_arm", "gripper"],
        mean_std_embedding_keys=["single_arm"],
        action_configs=[
            # single_arm: the actions in the data are already deltas
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            # gripper
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(movebench_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
