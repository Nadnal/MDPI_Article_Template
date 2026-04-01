"""Spatial analysis module for hand-to-object relationship."""

import numpy as np
from typing import Dict, Tuple, Optional
import logging


class SpatialAnalyzer:
    """Analyze spatial relationships between hand and target object."""

    def __init__(
        self,
        distance_threshold_near: float = 0.15,
        distance_threshold_far: float = 1.0,
        touch_margin_px: int = 20,
        touch_min_points: int = 2,
    ):
        """Initialize spatial analyzer.

        Args:
            distance_threshold_near: Distance considered "in reach" (meters)
            distance_threshold_far: Maximum tracking distance (meters)
        """
        self.logger = logging.getLogger('SpatialAnalyzer')
        self.distance_threshold_near = distance_threshold_near
        self.distance_threshold_far = distance_threshold_far
        self.touch_margin_px = int(touch_margin_px)
        self.touch_min_points = int(touch_min_points)

    def is_hand_touching_object(
        self,
        hand_keypoints: np.ndarray,
        object_bbox: Tuple,
        image_shape: Tuple,
        margin_px: Optional[int] = None,
        min_points: Optional[int] = None,
    ) -> Dict[str, float | bool | int]:
        """Check contact by counting hand points that enter bbox (with margin)."""
        if hand_keypoints is None or len(hand_keypoints) == 0:
            return {"touching": False, "points_inside": 0, "required_points": 0}

        h, w = int(image_shape[0]), int(image_shape[1])
        x1, y1, x2, y2 = [float(v) for v in object_bbox]
        margin = float(self.touch_margin_px if margin_px is None else margin_px)
        required = int(self.touch_min_points if min_points is None else min_points)

        kp = np.asarray(hand_keypoints, dtype=np.float32)
        kp_px = kp[:, :2].copy()
        kp_px[:, 0] *= max(w, 1)
        kp_px[:, 1] *= max(h, 1)

        inside = (
            (kp_px[:, 0] >= (x1 - margin))
            & (kp_px[:, 0] <= (x2 + margin))
            & (kp_px[:, 1] >= (y1 - margin))
            & (kp_px[:, 1] <= (y2 + margin))
        )
        points_inside = int(np.sum(inside))
        fingertip_indices = [4, 8, 12, 16, 20]
        fingertip_inside = int(np.sum(inside[fingertip_indices]))
        touching = points_inside >= max(required, 1)
        return {
            "touching": bool(touching),
            "points_inside": points_inside,
            "fingertip_inside": fingertip_inside,
            "required_points": max(required, 1),
            "margin_px": margin,
        }

    def analyze(self, hand_keypoints: np.ndarray, object_bbox: Tuple, image_shape: Tuple) -> Dict:
        """Analyze spatial relationship between hand and object.

        Args:
            hand_keypoints: Hand keypoints (21, 3) normalized [0, 1]
            object_bbox: Object bounding box [x1, y1, x2, y2] in pixels
            image_shape: Image shape (height, width)

        Returns:
            Dictionary with spatial analysis
        """
        # Get hand position
        hand_center = np.mean(hand_keypoints[:, :2], axis=0)  # Use only x, y

        # Get object center
        x1, y1, x2, y2 = object_bbox
        obj_center_px = np.array([(x1 + x2) / 2, (y1 + y2) / 2])

        # Normalize object center
        obj_center = obj_center_px.copy()
        obj_center[0] /= image_shape[1]
        obj_center[1] /= image_shape[0]

        # Calculate 2D distance in normalized space
        delta = obj_center - hand_center
        distance_2d = np.linalg.norm(delta)

        # Estimate 3D distance (using hand Z info)
        hand_z = np.mean(hand_keypoints[:, 2])
        distance_3d = np.sqrt(distance_2d ** 2 + hand_z ** 2)

        # Calculate direction
        direction = self._get_direction(delta)

        # Calculate relative position in 2D (hand-centric, used for movement guidance)
        relative_x = obj_center[0] - hand_center[0]
        relative_y = obj_center[1] - hand_center[1]

        # Person-centric direction uses image center as the user's body reference.
        person_center = np.array([0.5, 0.5], dtype=np.float32)
        person_delta = obj_center - person_center

        # Keep alignment hand-centric for grasping guidance.
        alignment = self._get_alignment(hand_center, obj_center)

        # Get object size
        obj_width = x2 - x1
        obj_height = y2 - y1
        obj_size = np.sqrt(obj_width ** 2 + obj_height ** 2) / max(image_shape)
        estimated_distance_m = self.estimate_distance_from_bbox(object_bbox, (int(image_shape[0]), int(image_shape[1])))
        clock_direction = self.to_clock_direction(person_delta)

        touch_info = self.is_hand_touching_object(hand_keypoints, object_bbox, image_shape)

        analysis = {
            'hand_center': hand_center,
            'object_center': obj_center,
            'object_bbox': object_bbox,
            'delta': delta,
            'relative_x': relative_x,
            'relative_y': relative_y,
            'person_delta': person_delta,
            'distance_2d': float(distance_2d),
            'distance_3d': float(distance_3d),
            'direction': direction,
            'alignment': alignment,
            'object_size': float(obj_size),
            'is_near': distance_2d < self.distance_threshold_near,
            'is_trackable': distance_2d < self.distance_threshold_far,
            'hand_z': float(hand_z),
            'estimated_distance_m': float(estimated_distance_m),
            'distance_text': self.format_distance_text(estimated_distance_m),
            'clock_direction': clock_direction,
            'clock_direction_person': clock_direction,
            'touch_detected': bool(touch_info['touching']),
            'touch_points_inside': int(touch_info['points_inside']),
            'touch_fingertip_inside': int(touch_info.get('fingertip_inside', 0)),
            'touch_required_points': int(touch_info['required_points']),
        }

        return analysis

    def to_clock_direction(self, delta: np.ndarray) -> str:
        """Convert hand->object vector to clock direction (1~12 o'clock)."""
        dx, dy = float(delta[0]), float(delta[1])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return "12"

        angle = (np.degrees(np.arctan2(dx, -dy)) + 360.0) % 360.0
        hour = int(np.round(angle / 30.0)) % 12
        hour = 12 if hour == 0 else hour
        return str(hour)

    def estimate_distance_from_bbox(self, object_bbox: Tuple, image_shape: Tuple[int, int],
                                    assumed_real_height_m: float = 0.22,
                                    focal_length_px: Optional[float] = None) -> float:
        """Estimate camera-to-object distance in meters from bbox height."""
        x1, y1, x2, y2 = object_bbox
        bbox_h = max(float(y2 - y1), 1.0)
        h, w = image_shape
        focal = focal_length_px or (max(h, w) * 1.2)
        est = (assumed_real_height_m * focal) / bbox_h
        return float(np.clip(est, 0.1, 3.0))

    def format_distance_text(self, distance_m: float) -> str:
        """Format distance in Chinese friendly text (cm/m)."""
        if distance_m < 1.0:
            return f"约{int(round(distance_m * 100))}厘米"
        return f"约{distance_m:.1f}米"

    def _get_direction(self, delta: np.ndarray) -> str:
        """Determine direction from hand to object.

        Args:
            delta: Difference vector [dx, dy]

        Returns:
            Direction string (e.g., 'upper_left', 'right', etc.)
        """
        dx, dy = delta

        # Determine primary direction
        horizontal = 'left' if dx < -0.05 else ('right' if dx > 0.05 else 'center')
        vertical = 'up' if dy < -0.05 else ('down' if dy > 0.05 else 'center')

        if horizontal == 'center' and vertical == 'center':
            return 'aligned'
        elif horizontal == 'center':
            return 'down' if vertical == 'down' else 'up'
        elif vertical == 'center':
            return 'right' if horizontal == 'right' else 'left'
        else:
            return f"{vertical}_{horizontal}"

    def _get_alignment(self, hand: np.ndarray, obj: np.ndarray) -> Dict[str, float]:
        """Calculate alignment between hand and object.

        Args:
            hand: Normalized hand position [x, y]
            obj: Normalized object position [x, y]

        Returns:
            Dictionary with horizontal and vertical alignment scores [0, 1]
        """
        # Horizontal alignment (0 = misaligned, 1 = perfectly aligned)
        x_diff = float(abs(hand[0] - obj[0]))
        h_align = max(0.0, 1.0 - x_diff * 2.0)  # Full alignment within 0.5 normalized distance

        # Vertical alignment
        y_diff = float(abs(hand[1] - obj[1]))
        v_align = max(0.0, 1.0 - y_diff * 2.0)

        return {
            'horizontal': float(h_align),
            'vertical': float(v_align),
            'overall': float((h_align + v_align) / 2),
        }

    def get_movement_instructions(self, analysis: Dict, movement_threshold: float = 0.05) -> str:
        """Get movement instructions based on spatial analysis.

        Args:
            analysis: Spatial analysis from analyze()
            movement_threshold: Minimum distance threshold for instructions

        Returns:
            Movement instruction string
        """
        if not analysis['is_trackable']:
            return "object out of range"

        if analysis['is_near']:
            return "move closer"

        direction = analysis['direction']
        distance = analysis['distance_2d']

        # Build instruction
        instructions = []

        # Distance instruction
        if distance > 0.4:
            instructions.append("move closer")
        elif distance > 0.2:
            instructions.append("move forward")

        # Direction instruction
        if direction != 'aligned':
            if direction == 'left':
                instructions.append("move left")
            elif direction == 'right':
                instructions.append("move right")
            elif direction == 'up':
                instructions.append("move up")
            elif direction == 'down':
                instructions.append("move down")
            elif 'left' in direction:
                instructions.append("move left")
            elif 'right' in direction:
                instructions.append("move right")

            if 'down' in direction and 'down' not in instructions[-1]:
                instructions.append("move down")
            elif 'up' in direction and 'up' not in instructions[-1]:
                instructions.append("move up")

        if not instructions:
            return "reach object"

        return " and ".join(instructions)

    def predict_grasp_readiness(self, analysis: Dict, hand_state: Optional[Dict] = None) -> Dict:
        """Predict if hand is ready for grasping.

        Args:
            analysis: Spatial analysis
            hand_state: Hand state information (open/closed)

        Returns:
            Dictionary with grasp readiness metrics
        """
        readiness = {
            'spatial_ready': analysis['is_near'],
            'alignment_ready': analysis['alignment']['overall'] > 0.6,
            'hand_ready': True,  # Would be determined from hand_state
            'overall_ready': False,
        }

        if hand_state:
            readiness['hand_ready'] = hand_state.get('is_open', True)

        readiness['overall_ready'] = (
            readiness['spatial_ready'] and
            readiness['alignment_ready'] and
            readiness['hand_ready']
        )

        return readiness

    def estimate_distance_meters(self, distance_pixels: float, camera_focal_length: float = 1000) -> float:
        """Estimate distance in meters from pixel distance.

        This is a simplified estimation. For accurate results, camera calibration is needed.

        Args:
            distance_pixels: Distance in pixels
            camera_focal_length: Camera focal length in pixels

        Returns:
            Estimated distance in meters
        """
        # Simplified model: assumes fixed object size
        estimated_distance = 0.1 * camera_focal_length / (distance_pixels + 1e-6)
        return max(0.1, min(3.0, estimated_distance))  # Clamp to reasonable range

    def draw_analysis(self, frame: np.ndarray, analysis: Dict) -> np.ndarray:
        """Draw spatial analysis on frame.

        Args:
            frame: Input frame
            analysis: Spatial analysis results

        Returns:
            Frame with drawn analysis
        """
        import cv2

        frame_viz = frame.copy()
        h, w = frame.shape[:2]

        # Draw hand center
        hand_px = (analysis['hand_center'] * np.array([w, h])).astype(int)
        cv2.circle(frame_viz, tuple(hand_px), 5, (0, 255, 0), -1)

        # Draw object center
        obj_center = analysis['object_center'] * np.array([w, h])
        obj_px = obj_center.astype(int)
        cv2.circle(frame_viz, tuple(obj_px), 5, (0, 0, 255), -1)

        # Draw line between hand and object
        cv2.line(frame_viz, tuple(hand_px), tuple(obj_px), (255, 255, 0), 2)

        # Draw direction arrow
        if analysis['direction'] != 'aligned':
            arrow_length = 50
            dx, dy = analysis['delta']
            norm = np.sqrt(dx ** 2 + dy ** 2) + 1e-6
            arrow_dx = (dx / norm) * arrow_length
            arrow_dy = (dy / norm) * arrow_length
            cv2.arrowedLine(frame_viz, tuple(hand_px),
                           (int(hand_px[0] + arrow_dx), int(hand_px[1] + arrow_dy)),
                           (255, 0, 255), 2)

        # Draw information text
        info = f"Dist: {analysis['distance_2d']:.3f} | Dir: {analysis['direction']}"
        cv2.putText(frame_viz, info, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        alignment_text = f"Align: H={analysis['alignment']['horizontal']:.2f} V={analysis['alignment']['vertical']:.2f}"
        cv2.putText(frame_viz, alignment_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame_viz
