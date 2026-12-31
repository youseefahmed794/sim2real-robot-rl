"""
Classical and Model-Based Baselines for Quadruped Locomotion.

Author: Youseef Abdel Tawwab
"""

from .trot_controller import AnalyticalTrotController
from .tracking_trot import TrackingTrotController

__all__ = ["AnalyticalTrotController", "TrackingTrotController"]
