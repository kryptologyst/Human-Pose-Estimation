"""
Human Pose Estimation Package

A comprehensive human pose estimation system using MediaPipe.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__description__ = "Human Pose Estimation with MediaPipe"

from .pose_estimator import PoseEstimator, create_sample_image
from .config_manager import ConfigManager, config
from .pose_analyzer import PoseAnalyzer, create_pose_comparison_plot

__all__ = [
    "PoseEstimator",
    "create_sample_image", 
    "ConfigManager",
    "config",
    "PoseAnalyzer",
    "create_pose_comparison_plot"
]
