"""Shared utilities for configuration, logging, geometry, and performance metrics."""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
import yaml


def _resolve_path(path_str: str) -> Path:
    """Resolve path relative to current working directory or this file directory."""
    path = Path(path_str)
    if path.is_absolute() and path.exists():
        return path

    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return cwd_path

    module_path = Path(__file__).resolve().parent / path
    if module_path.exists():
        return module_path

    return cwd_path


def load_config(config_path: str) -> SimpleNamespace:
    """Load YAML config and expose top-level keys as attributes."""
    resolved = _resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Config format invalid (expected dict): {resolved}")

    return SimpleNamespace(**data)


def load_object_classes(classes_path: str) -> Dict[str, Any]:
    """Load object class definitions from JSON."""
    resolved = _resolve_path(classes_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Object classes file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Object classes format invalid (expected dict): {resolved}")

    return data


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Setup project logger with optional file output."""
    logger = logging.getLogger("GraspingAssistant")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        file_path = _resolve_path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def calculate_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """Calculate Euclidean distance between two points."""
    return float(np.linalg.norm(np.asarray(point1) - np.asarray(point2)))


def calculate_angle(point1: np.ndarray, point2: np.ndarray, origin: np.ndarray) -> float:
    """Calculate included angle (degrees) between vectors origin->point1 and origin->point2."""
    v1 = np.asarray(point1) - np.asarray(origin)
    v2 = np.asarray(point2) - np.asarray(origin)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
    cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def normalize_coordinates(point: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    """Normalize pixel coordinate [x, y] to [0, 1]."""
    h, w = image_shape
    p = np.asarray(point, dtype=np.float32).copy()
    p[0] /= max(w, 1)
    p[1] /= max(h, 1)
    return p


def denormalize_coordinates(point: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    """Convert normalized coordinate [x, y] to pixels."""
    h, w = image_shape
    p = np.asarray(point, dtype=np.float32).copy()
    p[0] *= w
    p[1] *= h
    return p


def get_direction_string(dx: float, dy: float, threshold: float = 0.05) -> str:
    """Convert dx/dy to coarse direction text."""
    horizontal = "left" if dx < -threshold else ("right" if dx > threshold else "center")
    vertical = "up" if dy < -threshold else ("down" if dy > threshold else "center")

    if horizontal == "center" and vertical == "center":
        return "aligned"
    if horizontal == "center":
        return vertical
    if vertical == "center":
        return horizontal
    return f"{vertical}_{horizontal}"


class PerformanceMonitor:
    """Track rolling latency/FPS metrics for the pipeline."""

    def __init__(self, window_size: int = 120):
        self.window_size = window_size
        self.frame_times_ms: Deque[float] = deque(maxlen=window_size)
        self.detection_times_ms: Deque[float] = deque(maxlen=window_size)
        self.tracking_times_ms: Deque[float] = deque(maxlen=window_size)

    def add_frame_time(self, time_ms: float):
        self.frame_times_ms.append(float(time_ms))

    def add_detection_time(self, time_ms: float):
        self.detection_times_ms.append(float(time_ms))

    def add_tracking_time(self, time_ms: float):
        self.tracking_times_ms.append(float(time_ms))

    def add_latency(self, time_ms: float):
        self.add_frame_time(time_ms)

    def get_average_fps(self) -> float:
        if not self.frame_times_ms:
            return 0.0
        avg_ms = float(np.mean(self.frame_times_ms))
        return 1000.0 / avg_ms if avg_ms > 0 else 0.0

    def get_average_latency(self) -> float:
        return float(np.mean(self.frame_times_ms)) if self.frame_times_ms else 0.0

    def get_summary(self) -> Dict[str, float]:
        return {
            "avg_fps": self.get_average_fps(),
            "avg_latency_ms": self.get_average_latency(),
            "avg_detection_ms": float(np.mean(self.detection_times_ms)) if self.detection_times_ms else 0.0,
            "avg_tracking_ms": float(np.mean(self.tracking_times_ms)) if self.tracking_times_ms else 0.0,
        }
