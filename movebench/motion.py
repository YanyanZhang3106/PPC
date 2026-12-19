"""Target-motion estimate from the simulator state.

PPC needs the velocity of the target at every inference.  In MoveBench the
main results read it from the simulator, which isolates the wrapper from
perception errors.  Any other source that fills a :class:`ppc.MotionSignal`
(for example a point tracker on the camera images) can be used in its place.
"""
from __future__ import annotations

import numpy as np

from ppc import MotionSignal

from . import observation as O
from .tasks import CONTROL_DT

EPS = 1e-9


class SimulatorMotion:
    """Motion of the target object from privileged simulator state.

    The velocity is the displacement of the object over the last control step.
    Three rules keep it meaningful for the wrapper:

    * An object inside the gripper is part of the robot, not of the scene, so
      its velocity is reported as zero.
    * A displacement without a physical velocity means the object was moved
      discontinuously.  The estimate is flagged as inconsistent then.
    * The speed is bounded by ``max_speed``.

    Args:
        contact_radius: gripper-to-object distance in metres below which the
            object counts as held.
        max_speed: speed bound in metres per second.
    """

    def __init__(self, contact_radius: float = 0.03, max_speed: float = 1.0):
        self.contact_radius = contact_radius
        self.max_step = max_speed * CONTROL_DT
        self._positions: list[np.ndarray] = []
        self._discontinuous = False

    def reset(self, obs) -> None:
        """Start an episode from the first observation."""
        self._positions = [O.object_pose(obs)[:3].astype(np.float64)]
        self._discontinuous = False

    def observe(self, obs) -> None:
        """Record the object position after a control step."""
        self._positions.append(O.object_pose(obs)[:3].astype(np.float64))

    def estimate(self, obs) -> MotionSignal:
        """Motion of the object at the current observation."""
        gripper = O.tcp_pose(obs)[:3].astype(np.float32)
        target = O.object_pose(obs)[:3].astype(np.float32)
        in_contact = float(np.linalg.norm(gripper - target)) < self.contact_radius

        speed = 0.0
        direction = np.zeros(3, dtype=np.float32)
        if not in_contact:
            if len(self._positions) >= 2:
                step = self._positions[-1] - self._positions[-2]
            else:
                step = np.zeros(3, dtype=np.float64)
            step_norm = float(np.linalg.norm(step))
            physical_speed = float(np.linalg.norm(O.object_velocity(obs).astype(np.float64)))
            self._discontinuous = (physical_speed < EPS) and (step_norm > EPS)
            if step_norm > self.max_step:
                step = step * (self.max_step / step_norm)
            step_norm = float(np.linalg.norm(step))
            if step_norm > EPS:
                speed = step_norm
                direction = (step / step_norm).astype(np.float32)

        acceleration = O.object_acceleration(obs).astype(np.float32) * (CONTROL_DT ** 2)
        return MotionSignal(speed=speed, direction=direction, acceleration=acceleration,
                            consistent=not self._discontinuous)
