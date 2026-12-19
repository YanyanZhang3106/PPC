"""Closed-form pace and path correction for one action chunk.

A chunked policy plans a displacement ``dp`` per control step for a scene it
assumes to be static.  When the target moves with velocity ``v * d`` (speed
``v``, unit direction ``d``), PPC changes how the chunk is executed through two
channels, without touching the policy:

* **Pace.**  The chunk is traversed ``alpha`` times faster than planned.  The
  part of the target motion that lies along the plan is absorbed this way,

      alpha* = 1 + v * cos(theta) / |dp|,      cos(theta) = <d, dp> / |dp|,

  clipped below at 1.  A faster traversal also shortens the execution window,
  ``K_exec = ceil(H_eff / alpha*)``, so the policy observes the scene again
  sooner.

* **Path.**  What the pace channel leaves over is a residual displacement per
  control step.  It is added to the translational actions with a profile that
  decays over the window (:mod:`ppc.profiles`).

Two scalars modulate the correction:

* ``rho`` in [0, 1], the cosine between the velocity estimates at two
  consecutive chunks, clipped at zero.  The executed pace is
  ``1 + rho * (alpha* - 1)``, the residual is
  ``v * d - (1 - rho) * (alpha* - 1) * dp`` and the offsets are scaled by
  ``rho``.  A steady target gets the full correction.  A target whose motion
  has just changed direction gets none, while the window still shortens.
* ``nu`` in {0, 1}, a consistency flag of the motion estimate.  When it is 0
  (for example after a discontinuous jump of the target) the chunk is executed
  as the bare policy would execute it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import PPCConfig
from .profiles import acceleration_profile, regularized_profile

EPS = 1e-9


@dataclass
class Correction:
    """Result of :func:`compute_unified_correction` for one chunk.

    Attributes:
        alpha: executed pace, ``>= 1``.
        residual: residual displacement per control step in metres, shape ``(3,)``.
        offsets: path offsets in metres, shape ``(K_exec, 3)``.  The number of
            rows is the length of the execution window.
        cos_theta: cosine between the target motion and the plan, or ``None``
            when there is no motion or no plan displacement.
        info: intermediate quantities, for logging.
    """

    alpha: float
    residual: np.ndarray
    offsets: np.ndarray
    cos_theta: Optional[float] = None
    info: dict = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        """``K_exec``, the number of control steps to execute before the next inference."""
        return int(self.offsets.shape[0])


def compute_unified_correction(
    speed: float,
    direction: np.ndarray,
    plan_step: np.ndarray,
    plan_step_norm: float,
    config: PPCConfig,
    *,
    acceleration: Optional[np.ndarray] = None,
    alpha_prev: float = 1.0,
    velocity_prev: Optional[np.ndarray] = None,
    confidence: float = 1e12,
    irregular: bool = False,
    consistent: bool = True,
) -> Correction:
    """Compute pace, residual and path offsets for one chunk.

    Args:
        speed: target speed ``v`` in metres per control step.
        direction: unit direction ``d`` of the target motion, shape ``(3,)``.
        plan_step: plan displacement ``dp`` per control step in metres, shape ``(3,)``.
        plan_step_norm: ``|dp|``.
        config: wrapper constants.
        acceleration: target acceleration in metres per control step squared.
            ``None`` or zero gives the first-order solution.
        alpha_prev: pace executed for the previous chunk.
        velocity_prev: target velocity used for the previous chunk, or ``None``.
        confidence: confidence of the motion estimate.  The pace estimate is
            blended with ``alpha_prev`` by the gain of a scalar Kalman update.
            The gain goes to 1 for a noise-free estimate, which gives the
            closed-form pace.
        irregular: state of the regime latch.  When set, the execution window
            is capped at a quarter of the chunk.
        consistent: ``nu``.  ``False`` bypasses the correction for this chunk.
    """
    K = config.min_exec_steps
    T = config.chunk_length
    H = config.exec_horizon

    accel = (np.zeros(3, dtype=np.float32) if acceleration is None
             else np.asarray(acceleration, dtype=np.float32))
    accel_norm = float(np.linalg.norm(accel))

    if speed < EPS or plan_step_norm < EPS:
        # Nothing to correct: execute the chunk as the bare policy does.
        return Correction(
            alpha=1.0,
            residual=np.zeros(3, dtype=np.float32),
            offsets=np.zeros((H, 3), dtype=np.float32),
        )

    cos_theta = float(np.dot(direction, plan_step) / plan_step_norm)

    # ---- pace ----------------------------------------------------------------
    if accel_norm > EPS:
        # A constant acceleration adds its own projection on the plan, weighted
        # by the ratio of the cubic and quadratic step sums over the window.
        sum_sq = K * (K + 1) * (2 * K + 1) / 6.0
        sum_cu = (K * (K + 1) / 2.0) ** 2
        cos_theta_acc = float(np.dot(accel, plan_step) / (accel_norm * plan_step_norm))
        alpha_estimate = (1.0
                          + speed * cos_theta / plan_step_norm
                          + sum_cu / (2.0 * sum_sq) * accel_norm * cos_theta_acc / plan_step_norm)
    else:
        alpha_estimate = 1.0 + speed * cos_theta / plan_step_norm

    # Blend with the previous pace according to the confidence of the estimate.
    sum_sq = K * (K + 1) * (2 * K + 1) / 6.0
    noise = (config.signal_resolution ** 2) / max(float(confidence or 0.0), 1e-6)
    noise = noise / (sum_sq * max(plan_step_norm ** 2, 1e-12))
    gain = config.process_variance / (config.process_variance + noise)
    alpha_pace = alpha_prev + gain * (alpha_estimate - alpha_prev)
    alpha_pace = float(max(alpha_pace, 1.0))

    # ---- rho: agreement of consecutive velocity estimates ----------------------
    rho = 1.0
    if speed > EPS and velocity_prev is not None:
        velocity = speed * np.asarray(direction, dtype=np.float64)
        previous = np.asarray(velocity_prev, dtype=np.float64)
        norm_now = float(np.linalg.norm(velocity))
        norm_prev = float(np.linalg.norm(previous))
        if norm_now > EPS and norm_prev > EPS:
            rho = max(0.0, float(np.dot(velocity, previous)) / (norm_now * norm_prev))

    # ---- execution window ------------------------------------------------------
    num_steps = max(K, min(int(np.ceil(H / max(alpha_pace, 1.0))), H))
    if irregular:
        num_steps = max(K, min(num_steps, T // 4))

    # The executed pace is shrunk by rho and must fit the chunk: alpha * K_exec <= T.
    alpha = 1.0 + rho * (alpha_pace - 1.0)
    alpha = min(alpha, float(T) / float(num_steps))

    # ---- path ------------------------------------------------------------------
    residual = (speed * direction
                - (1.0 - rho) * (alpha_pace - 1.0) * plan_step).astype(np.float32)

    if not consistent:
        alpha = 1.0
        residual = np.zeros(3, dtype=np.float32)
        num_steps = H

    gain = max(float(gain), 1e-3)
    offsets = regularized_profile(residual, num_steps, 1.0 / gain)
    if accel_norm > EPS:
        offsets = offsets + gain * acceleration_profile(accel, num_steps)
    offsets = offsets * rho
    if not consistent:
        offsets = np.zeros_like(offsets)

    return Correction(
        alpha=alpha,
        residual=residual,
        offsets=offsets,
        cos_theta=cos_theta,
        info={
            "alpha_estimate": float(alpha_estimate),
            "alpha_pace": float(alpha_pace),
            "gain": float(gain),
            "rho": float(rho),
            "nu": 1.0 if consistent else 0.0,
        },
    )


def retime_chunk(chunk: np.ndarray, alpha: float, offsets: np.ndarray,
                 action_scale: float) -> np.ndarray:
    """Execute a chunk at pace ``alpha`` and add the path offsets.

    Control step ``j`` executes the chunk entries ``[floor(alpha * j),
    floor(alpha * (j + 1)))``.  Their arm deltas are summed, so the arm covers
    the planned displacement of the whole window in one control step.  The
    gripper command is the last one of the window.

    Args:
        chunk: actions of the policy, shape ``(T, 7)``: six arm deltas and one
            gripper command.
        alpha: pace, ``>= 1``.
        offsets: path offsets in metres, shape ``(K_exec, 3)``.
        action_scale: see :class:`ppc.config.PPCConfig`.

    Returns:
        Actions to execute, shape ``(K_exec, 7)``.
    """
    T = chunk.shape[0]
    num_steps = offsets.shape[0]
    if int(np.ceil(alpha * num_steps)) > T:
        alpha = max(T / num_steps, 1.0)
    metres_to_action = 1.0 / action_scale
    actions = []
    for j in range(num_steps):
        start = min(int(alpha * j), T - 1)
        end = min(max(int(alpha * (j + 1)), start + 1), T)
        window = chunk[start:end]
        arm = window[:, :6].sum(axis=0).astype(np.float32)
        arm[:3] = arm[:3] + offsets[j].astype(np.float32) * metres_to_action
        actions.append(np.concatenate([arm, window[-1, 6:]]))
    return np.stack(actions, axis=0).astype(np.float32)
