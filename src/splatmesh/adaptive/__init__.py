"""Native sparse adaptive Gaussian mesher.

This module is part of remi-splat-mesh; Cloud and the Blender add-on import it
from the package instead of carrying their own snapshots.
"""
from .backend import AdaptiveConfig, reconstruct
from .support import Config as ThresholdConfig

__all__ = ["AdaptiveConfig", "ThresholdConfig", "reconstruct"]
__version__ = "1.0.0"
