"""Within-chunk offset profiles of the path channel.

The path channel spreads a residual displacement ``r`` over the ``K`` control
steps of one execution window.  Minimising tracking error plus a quadratic
penalty ``lam`` on the offset effort gives the closed-form weights

    w_k(lam) = 1 - cosh((k + 1/2) * omega) / cosh((K + 1/2) * omega),
    omega    = arccosh(1 + 1 / (2 * lam)),

so that ``offset_k = w_k * r``.  At ``lam = 1`` the weights reduce to ratios of
odd-indexed Fibonacci numbers, ``w_k = 1 - F_{2k+1} / F_{2K+1}``, which is the
form used in the paper.  A constant acceleration adds a second-order term whose
weights involve the Lucas numbers, the other solution of the same recurrence.
"""
from __future__ import annotations

import numpy as np


def fibonacci(n: int) -> list[int]:
    """Return ``[F_0, ..., F_n]`` with ``F_0 = 0`` and ``F_1 = 1``."""
    seq = [0, 1]
    for _ in range(n - 1):
        seq.append(seq[-1] + seq[-2])
    return seq[: n + 1]


def lucas(n: int) -> list[int]:
    """Return ``[L_0, ..., L_n]`` with ``L_0 = 2`` and ``L_1 = 1``."""
    seq = [2, 1]
    for _ in range(n - 1):
        seq.append(seq[-1] + seq[-2])
    return seq[: n + 1]


def regularized_profile(residual: np.ndarray, num_steps: int, lam: float) -> np.ndarray:
    """Offsets for an effort penalty ``lam`` on the path channel.

    ``lam -> 0`` applies the full residual at every step, ``lam = 1`` gives the
    Fibonacci profile and ``lam -> inf`` switches the path channel off.

    Args:
        residual: residual displacement per control step, shape ``(3,)``.
        num_steps: ``K``, the number of control steps in the window.
        lam: effort penalty, ``lam > 0``.

    Returns:
        Array of shape ``(K, 3)``.
    """
    residual = np.asarray(residual, dtype=np.float32)
    if num_steps <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    lam = max(float(lam), 1e-3)
    omega = float(np.arccosh(1.0 + 1.0 / (2.0 * lam)))
    if omega * (num_steps + 0.5) > 30.0:
        # cosh overflows for large arguments; its ratio is a plain exponential there.
        weights = np.array(
            [1.0 - float(np.exp((k + 0.5 - (num_steps + 0.5)) * omega)) for k in range(num_steps)],
            dtype=np.float32,
        )
    else:
        denom = float(np.cosh((num_steps + 0.5) * omega))
        weights = np.array(
            [1.0 - float(np.cosh((k + 0.5) * omega)) / denom for k in range(num_steps)],
            dtype=np.float32,
        )
    return weights[:, None] * residual[None, :]


def acceleration_profile(acceleration: np.ndarray, num_steps: int) -> np.ndarray:
    """Second-order offsets for a constant target acceleration.

        offset_k = (a / 2) * g_k,
        g_k      = (2k + 1) - L_{2k+1} + (F_{2k+1} / F_{2K+1}) * (L_{2K+1} - (2K + 1)).

    Args:
        acceleration: target acceleration in metres per control step squared, shape ``(3,)``.
        num_steps: ``K``, the number of control steps in the window.

    Returns:
        Array of shape ``(K, 3)``.
    """
    fib = fibonacci(2 * num_steps + 1)
    luc = lucas(2 * num_steps + 1)
    fib_last = float(fib[2 * num_steps + 1])
    anchor = float(luc[2 * num_steps + 1]) - (2 * num_steps + 1)
    weights = np.array(
        [
            (2 * k + 1) - float(luc[2 * k + 1]) + float(fib[2 * k + 1]) / fib_last * anchor
            for k in range(num_steps)
        ],
        dtype=np.float32,
    )
    return (weights[:, None] * np.asarray(acceleration, dtype=np.float32)[None, :]) / 2.0
