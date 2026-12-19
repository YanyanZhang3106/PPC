"""
Motion-planning solutions for the random-YCB MoveBench envs.

For each episode we deterministically pre-pick the YCB object from the seed,
pass `object_id` in reset options so the env builds that exact object, and
synthesize the matching language instruction "Pick up the <name>." so the
recorded metadata.json stays consistent with the scene.

Under the hood each wrapper delegates to either MoveBenchPickStaticCubeSolution
(static) or PickDynamicCubeSolution (all 5 dynamic regimes — the generic
solver already handles velocity look-ahead, teleport detection, StopAndGo
pause awareness, and XY drift self-recovery).
"""

from __future__ import annotations

import functools

import numpy as np

from nebula.benchmarks.movebench.ycb_random_variants import (
    CANDIDATE_YCB,
    OBJECT_NAME_MAP,
)

from .pick_dynamic_cube import PickDynamicCubeSolution
from .pick_static_cube import MoveBenchPickStaticCubeSolution


@functools.lru_cache(maxsize=1)
def _balanced_object_sequence(n: int = 4096) -> list[str]:
    """Pre-shuffled balanced sequence of object_ids.

    Every object appears the same number of times; the sequence is then
    shuffled with a fixed seed, so the object of a given seed is reproducible.
    """
    rng = np.random.default_rng(42)
    keys = sorted(CANDIDATE_YCB.keys())
    reps = (n + len(keys) - 1) // len(keys)
    seq = keys * reps
    rng.shuffle(seq)
    return seq[:n]


def _pick_and_instruct(seed):
    """Deterministic, uniformly-balanced (object_id, name, instruction) from seed."""
    seq = _balanced_object_sequence()
    idx = (seed if seed is not None else 0) % len(seq)
    obj_id = seq[idx]
    obj_name = OBJECT_NAME_MAP[obj_id]
    instruction = f"Pick up the {obj_name}."
    return obj_id, obj_name, instruction


def _run_dynamic(env, seed, debug, vis, hover_steps: int):
    obj_id, _, instruction = _pick_and_instruct(seed)
    return PickDynamicCubeSolution(
        env, seed=seed, debug=debug, vis=vis,
        instruction=instruction,
        extra_reset_options={"object_id": obj_id},
        hover_steps=hover_steps,
    )


# Hover steps before the approach, per regime. With zero the arm follows the
# object from the first step.
HOVER_STEPS = {
    "static":         0,
    "moving":         0,
    "accelerating":   0,
    "random_walk":    0,
    "stop_and_go":    0,
    "teleporting":    0,
}


def MoveBenchPickStaticYCBRandomSolution(env, seed=None, debug=False, vis=False):
    obj_id, _, instruction = _pick_and_instruct(seed)
    return MoveBenchPickStaticCubeSolution(
        env, seed=seed, debug=debug, vis=vis,
        instruction=instruction,
        extra_reset_options={"object_id": obj_id},
    )


def MoveBenchPickMovingYCBEasyRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["moving"])


def MoveBenchPickMovingYCBMediumRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["moving"])


def MoveBenchPickMovingYCBHardRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["moving"])


def MoveBenchPickAcceleratingYCBEasyRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["accelerating"])


def MoveBenchPickAcceleratingYCBRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["accelerating"])


def MoveBenchPickAcceleratingYCBHardRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["accelerating"])


def MoveBenchPickRandomWalkYCBRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["random_walk"])


def MoveBenchPickStopAndGoYCBRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["stop_and_go"])


def MoveBenchPickTeleportingYCBRandomSolution(env, seed=None, debug=False, vis=False):
    return _run_dynamic(env, seed, debug, vis, HOVER_STEPS["teleporting"])
