"""Additions to ``openpi/src/openpi/training/config.py`` for MoveBench.

1. Add the import next to the other policy imports:

       import openpi.policies.movebench_policy as movebench_policy

2. Paste the code below right above the line ``_CONFIGS = [``.

3. Add ``*_MOVEBENCH_CONFIGS,`` as an entry of the ``_CONFIGS`` list.
"""


@dataclasses.dataclass(frozen=True)
class LeRobotMoveBenchDataConfig(DataConfigFactory):
    """Data config for the MoveBench LeRobot dataset."""

    # The dataset stores the action under the key ``action``.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.base_camera",
                        "observation/wrist_image": "observation.images.hand_camera",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[movebench_policy.MoveBenchInputs(model_type=model_config.model_type)],
            outputs=[movebench_policy.MoveBenchOutputs()],
        )
        # The actions of the dataset are already end-effector deltas with an
        # absolute gripper command, so no delta transform is applied.
        model_transforms = ModelTransformFactory()(model_config)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


_MOVEBENCH_CONFIGS = [
    TrainConfig(
        name="pi05_movebench",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=20),
        data=LeRobotMoveBenchDataConfig(
            repo_id="yanyanzhang/MoveBench",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=30_000,
        batch_size=32,
    ),
    TrainConfig(
        name="pi0_movebench",
        model=pi0_config.Pi0Config(action_horizon=20),
        data=LeRobotMoveBenchDataConfig(
            repo_id="yanyanzhang/MoveBench",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        batch_size=32,
    ),
]
