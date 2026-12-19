"""Stateful PPC wrapper around a chunked policy.

Typical use::

    controller = PPCController(PPCConfig())
    controller.reset(tcp_position)
    while not done:
        chunk = policy(observation)                       # (T, 7)
        actions, _ = controller.correct(chunk, motion)    # (K_exec, 7)
        for action in actions:
            observation = env.step(action)
            controller.observe(tcp_position, target_velocity, target_position)

The policy is queried again after the ``K_exec`` returned actions.  The wrapper
needs three things from the outside: the chunk, an estimate of the target
motion (:class:`MotionSignal`) and the end-effector position after every step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import PPCConfig
from .correction import EPS, Correction, retime_chunk, compute_unified_correction
from .latch import RegimeLatch


@dataclass
class MotionSignal:
    """Estimate of the target motion at the time of an inference.

    Attributes:
        speed: metres per control step.
        direction: unit vector, shape ``(3,)``.  Zero when ``speed`` is zero.
        acceleration: metres per control step squared, shape ``(3,)``.
        consistent: ``False`` when the estimate cannot be trusted for this
            chunk, for example after a discontinuous jump of the target.
        confidence: confidence of the estimate.  Large values mean noise-free.
    """

    speed: float
    direction: np.ndarray
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    consistent: bool = True
    confidence: float = 1e12


class PPCController:
    """Turns the chunks of a policy into corrected actions.

    Args:
        config: wrapper constants.
    """

    def __init__(self, config: Optional[PPCConfig] = None):
        self.config = config or PPCConfig()
        self.latch = RegimeLatch(self.config.latch_beta, self.config.chunk_length,
                                 self.config.min_exec_steps)
        self._tcp_trail: list[np.ndarray] = []
        self._alpha_prev = 1.0
        self._velocity_prev: Optional[np.ndarray] = None

    def reset(self, tcp_position) -> None:
        """Start an episode at the given end-effector position."""
        self._tcp_trail = [np.asarray(tcp_position, dtype=np.float32).flatten()[:3]]
        self._alpha_prev = 1.0
        self._velocity_prev = None
        self.latch.reset()

    def observe(self, tcp_position, target_velocity=None, target_position=None) -> None:
        """Record the scene after a control step."""
        tcp_position = np.asarray(tcp_position).flatten()[:3]
        self._tcp_trail.append(tcp_position.astype(np.float32))
        if target_position is not None:
            if target_velocity is None:
                target_velocity = np.zeros(3)
            self.latch.observe(target_velocity, tcp_position, target_position)

    def plan_step(self, chunk: np.ndarray) -> np.ndarray:
        """Plan displacement per control step in metres, shape ``(3,)``.

        Measured from the end-effector positions of the last ``K`` control
        steps.  Before ``K`` steps have been executed it is predicted from the
        first ``K`` actions of the chunk.
        """
        K = self.config.min_exec_steps
        if len(self._tcp_trail) >= K + 1:
            step = (self._tcp_trail[-1] - self._tcp_trail[-K - 1]) / float(K)
        else:
            step = chunk[:K, :3].mean(axis=0).astype(np.float32) * self.config.action_scale
        return step.astype(np.float32)

    def correct(self, chunk: np.ndarray, motion: MotionSignal) -> tuple[np.ndarray, Correction]:
        """Correct one chunk.

        Args:
            chunk: actions of the policy, shape ``(T, 7)``.
            motion: estimate of the target motion at this inference.

        Returns:
            The actions to execute, shape ``(K_exec, 7)``, and the correction
            they were computed from.
        """
        plan_step = self.plan_step(chunk)
        plan_step_norm = float(np.linalg.norm(plan_step))
        irregular = self.latch.update()

        correction = compute_unified_correction(
            motion.speed, motion.direction, plan_step, plan_step_norm, self.config,
            acceleration=motion.acceleration,
            alpha_prev=self._alpha_prev,
            velocity_prev=self._velocity_prev,
            confidence=motion.confidence,
            irregular=irregular,
            consistent=motion.consistent,
        )
        correction.info["plan_step"] = plan_step
        correction.info["irregular"] = bool(irregular)

        self._alpha_prev = float(correction.alpha)
        if motion.speed > EPS:
            self._velocity_prev = (
                motion.speed * np.asarray(motion.direction, dtype=np.float64)).copy()

        actions = retime_chunk(chunk, correction.alpha, correction.offsets,
                               self.config.action_scale)
        return actions, correction
