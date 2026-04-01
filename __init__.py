"""Interactive Vision-Assisted Object Grasping System for the Visually Impaired.

A comprehensive computer vision system that helps visually impaired users
safely and efficiently pick up specific target objects through real-time
audio guidance.

Key Components:
- Object Detection: YOLOv5-based detection of household objects
- Hand Tracking: MediaPipe-based hand position and pose estimation
- Spatial Analysis: Distance and direction calculation between hand and object
- Audio Guidance: Text-to-speech based real-time instructions

Main Classes:
- GraspingAssistant: Main system orchestrator
- ObjectDetector: YOLO object detection module
- HandTracker: MediaPipe hand tracking module
- SpatialAnalyzer: Spatial relationship analysis
- AudioGuide: Text-to-speech audio guidance

Usage Example:
    from main_pipeline import GraspingAssistant

    assistant = GraspingAssistant(config_path='config.yaml')
    assistant.set_target_object('bottle')
    assistant.run_camera_stream()
"""

__version__ = '1.0.0'
__author__ = 'COMP5523 Group'
__description__ = 'Interactive Vision-Assisted Object Grasping System'

from main_pipeline import GraspingAssistant
from object_detector import ObjectDetector
from hand_tracker import HandTracker
from spatial_analyzer import SpatialAnalyzer
from audio_guide import AudioGuide, GuidancePolicy
from utils import load_config, load_object_classes, setup_logging, PerformanceMonitor

__all__ = [
    'GraspingAssistant',
    'ObjectDetector',
    'HandTracker',
    'SpatialAnalyzer',
    'AudioGuide',
    'GuidancePolicy',
    'load_config',
    'load_object_classes',
    'setup_logging',
    'PerformanceMonitor',
]
