"""Regime latch: shorter execution windows while the target moves irregularly.

The pace and path solution assumes that the target keeps its velocity over one
execution window.  The latch watches the direction of the target velocity from
chunk to chunk.  A direction change raises its level ``m``; while ``m`` is above
the activation threshold the execution window is capped at a quarter of the
chunk, so the policy re-observes the scene more often.

    trigger  = 1 if cos(v_now, v_prev) < 1/2 else 0
    m       <- beta_in + (1 - beta_in) * m                  on a trigger
    m       <- (1 - beta_in * (1 - s)) * m                  otherwise
    c       <- beta_out * trigger + (1 - beta_out) * c      slow average of triggers
    s        = c / (c + m_th)

``c`` tracks how frequent direction changes are.  Under persistent irregular
motion ``s`` approaches 1 and the level stops decaying, so the latch stays on
between triggers.

Only ``beta_in`` is free.  The other constants follow from it and from the
chunk geometry:

    beta_out = 1 - 2 ** (-K / T)              half-life of one chunk budget
    m_th     = beta_in * (1 - beta_in) ** 2   one trigger keeps the latch on for two chunks
"""
from __future__ import annotations

from typing import Optional

import numpy as np

EPS = 1e-8


class RegimeLatch:
    """State machine that flags irregular target motion.

    Call :meth:`observe` after every control step and :meth:`update` once per
    chunk, right before the correction is solved.

    Args:
        beta: ``beta_in``.
        chunk_length: ``T``.
        min_exec_steps: ``K``.
        trigger_cos: a trigger fires when the cosine between consecutive
            velocity directions falls below this value.
        contact_radius: gripper-to-target distance in metres below which the
            target counts as held.  The latch is cleared then.
    """

    def __init__(self, beta: float = 0.3, chunk_length: int = 16, min_exec_steps: int = 2,
                 trigger_cos: float = 0.5, contact_radius: float = 0.03):
        self.beta = beta
        self.beta_slow = 1.0 - 2.0 ** (-min_exec_steps / float(chunk_length))
        self.threshold = beta * (1.0 - beta) ** 2
        self.trigger_cos = trigger_cos
        self.contact_radius = contact_radius
        self._observation: Optional[tuple] = None
        self.reset()

    def reset(self) -> None:
        """Clear the state at the start of an episode."""
        self.level = 0.0
        self.slow = 0.0
        self.active = False
        self._velocity_prev = None
        self._observation = None

    def observe(self, target_velocity, gripper_position, target_position) -> None:
        """Record the scene after a control step."""
        self._observation = (
            np.asarray(target_velocity).flatten()[:3].astype(np.float64),
            np.asarray(gripper_position).flatten()[:3],
            np.asarray(target_position).flatten()[:3],
        )

    def update(self) -> bool:
        """Advance the latch by one chunk and return whether it is active."""
        trigger = 0.0
        if self._observation is not None:
            velocity, gripper, target = self._observation
            speed = float(np.linalg.norm(velocity))
            previous = self._velocity_prev
            if speed > EPS and previous is not None:
                speed_prev = float(np.linalg.norm(previous))
                if speed_prev > EPS:
                    cos = max(0.0, float(np.dot(velocity, previous)) / (speed * speed_prev))
                    trigger = 1.0 if cos < self.trigger_cos else 0.0
            if speed > EPS:
                self._velocity_prev = velocity.copy()
            if float(np.linalg.norm(gripper - target)) < self.contact_radius:
                # The target is in the gripper: its motion is no longer external.
                self.level = 0.0
                self.slow = 0.0
                self._velocity_prev = None

        self.slow = self.beta_slow * trigger + (1.0 - self.beta_slow) * self.slow
        sticky = self.slow / (self.slow + self.threshold)
        if trigger > 0.5:
            self.level = self.beta * 1.0 + (1.0 - self.beta) * self.level
        else:
            self.level = (1.0 - self.beta * (1.0 - sticky)) * self.level
        self.active = self.level > self.threshold
        return self.active
