"""Configuration of the Pace-and-Path Correction (PPC) wrapper."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PPCConfig:
    """Constants of the wrapper.  None of them is learned.

    Attributes:
        chunk_length: ``T``, the number of actions in one chunk of the policy.
        min_exec_steps: ``K``, the shortest execution window in control steps.
            It is also the window over which the plan displacement is measured.
        exec_horizon: ``H_eff``, the number of control steps the bare policy
            executes per chunk.  PPC never executes more than this.
        action_scale: ratio between the end-effector displacement realised in
            one control step and the commanded action.  It converts path
            offsets from metres to action units, and it bootstraps the plan
            displacement before the first actions have been executed.
        latch_beta: ``beta_in``, the rate of the regime latch.  The other latch
            constants are derived from it, see :class:`ppc.latch.RegimeLatch`.
        process_variance: prior variance of the pace between two chunks.
        signal_resolution: spatial resolution of the motion estimate in metres.
            Together with the confidence of the estimate it sets how strongly
            a new pace estimate is trusted over the previous one.
    """

    chunk_length: int = 16
    min_exec_steps: int = 2
    exec_horizon: int = 10
    action_scale: float = 0.04
    latch_beta: float = 0.3
    process_variance: float = 1.8
    signal_resolution: float = 0.01
