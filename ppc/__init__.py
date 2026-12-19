"""Pace-and-Path Correction (PPC): a training-free wrapper for chunked VLA policies."""
from .config import PPCConfig
from .controller import MotionSignal, PPCController
from .correction import Correction, retime_chunk, compute_unified_correction
from .latch import RegimeLatch

__all__ = [
    "PPCConfig",
    "PPCController",
    "MotionSignal",
    "Correction",
    "RegimeLatch",
    "compute_unified_correction",
    "retime_chunk",
]
