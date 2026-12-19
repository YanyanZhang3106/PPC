# [ICLR 2027] Overcoming Dynamics-Blindness: Training-Free Pace-and-Path Correction for VLA Models

[![arXiv](https://img.shields.io/badge/arXiv-2605.11459-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.11459)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR%202027-8c1b13)](https://openreview.net/forum?id=5LLu9seteI)
[![Dataset](https://img.shields.io/badge/Dataset-MoveBench-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/yanyanzhang/MoveBench)

![PPC framework](assets/framework.png)

## Installation

```bash
git clone https://github.com/YanyanZhang3106/PPC.git
cd PPC
pip install -e ".[sim]"
python -m nebula.utils.download_asset ycb
```

The last command downloads the YCB object models. `pip install -e .` is enough to use the wrapper alone.

To evaluate a policy, install this package into the Python environment of that policy: [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) for GR00T N1.6, [openpi](https://github.com/Physical-Intelligence/openpi) for pi0 and pi0.5, [LeRobot](https://github.com/huggingface/lerobot) for SmolVLA.

## Using PPC

```python
from ppc import MotionSignal, PPCConfig, PPCController

controller = PPCController(PPCConfig(chunk_length=16))
controller.reset(tcp_position)

while not done:
    chunk = policy(observation)                                # (T, 7) actions
    motion = MotionSignal(speed, direction, acceleration)      # target motion per control step
    actions, _ = controller.correct(chunk, motion)             # (K, 7) actions to execute
    for action in actions:
        observation = env.step(action)
        controller.observe(tcp_position, target_velocity, target_position)
```

The policy is queried again after the returned actions have been executed. `ppc/correction.py` contains the closed-form solution and `ppc/latch.py` the regime latch.

## MoveBench

| Task | Motion of the object |
|---|---|
| `Static` | none |
| `Moving-Easy`, `Moving-Medium`, `Moving-Hard` | constant velocity, 1-2, 2-4 and 4-8 cm/s |
| `Accelerating-Easy`, `Accelerating-Medium`, `Accelerating-Hard` | initial speed 2-3 cm/s, constant acceleration 2-3, 3-5 and 5-9 cm/s² |
| `RandomWalk` | 5 cm/s, new direction every 5-12 steps |
| `StopAndGo` | 7 cm/s for 3-7 steps, then at rest for 3-6 steps |
| `Teleport` | at rest, with two jumps of at least 8 cm |

Evaluate a fine-tuned policy with PPC:

```bash
python -m movebench.evaluate --policy gr00t --checkpoint /path/to/checkpoint \
    --method ppc --tasks dynamic --output results/gr00t_ppc.json
```

- `--policy`: `gr00t`, `pi0`, `pi05` or `smolvla`.
- `--method`: `ppc`, or `bare` for the policy alone.
- `--tasks`: task names, or the groups `all`, `dynamic`, `static`, `moving`, `accelerating`, `irregular`.

## Fine-tuning

The policies are fine-tuned on the MoveBench demonstrations with the training code of their own repositories. The hyperparameters are listed in the appendix of the paper.

- GR00T N1.6: pass `finetune/gr00t/modality_config.py` as the modality config, with the embodiment tag `NEW_EMBODIMENT`.
- pi0 and pi0.5: follow `finetune/openpi/config_patch.py` to register the configs `pi0_movebench` and `pi05_movebench` in openpi. The evaluation needs them as well.
- SmolVLA: `finetune/smolvla/train.sh` converts the dataset for LeRobot and runs its training command, starting from `lerobot/smolvla_base`.

To evaluate another VLA, see [Adding a new VLA](docs/new_vla.md).

## Citation

```bibtex
@article{zhang2026overcoming,
  title={Overcoming Dynamics-Blindness: Training-Free Pace-and-Path Correction for VLA Models},
  author={Zhang, Yanyan and Song, Chaoda and Singh, Vikash and Li, Xinpeng and Ye, Kai and Hu, Zhe and Pu, Zhongzhu and Yin, Yu and Chaudhary, Vipin},
  journal={arXiv preprint arXiv:2605.11459},
  year={2026}
}
```

MoveBench is built upon [ManiSkill](https://github.com/haosulab/ManiSkill) and [NEBULA](https://github.com/JerryPeng0201/NEBULA-Alpha). We thank the authors of ManiSkill for open-sourcing their simulator. If you use MoveBench, please cite both as well.
