"""Hand tracking module using MediaPipe."""

import cv2
import mediapipe as mp
import numpy as np
from typing import Dict, Optional, Tuple, List
import logging


class HandTracker:
    """Hand tracking using MediaPipe Hands."""

    # Hand keypoint indices for easy access
    WRIST = 0
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    PALM_CENTER = None  # Calculated as average

    def __init__(self, max_hands: int = 2, detection_confidence: float = 0.7, tracking_confidence: float = 0.5):
        """Initialize hand tracker.

        Args:
            max_hands: Maximum number of hands to detect
            detection_confidence: Confidence threshold for hand detection
            tracking_confidence: Confidence threshold for hand tracking
        """
        self.logger = logging.getLogger('HandTracker')
        self.max_hands = max_hands

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.logger.info(f"Hand tracker initialized with max_hands={max_hands}")

    def detect(self, frame: np.ndarray) -> Dict:
        """Detect hands in frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Dictionary with hand detections
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run hand detection
        results = self.hands.process(frame_rgb)

        detections = {
            'hands': [],
            'keypoints': [],
            'handedness': [],
            'frame_shape': frame.shape,
            'num_hands': 0,
        }

        if results.multi_hand_landmarks:
            detections['num_hands'] = len(results.multi_hand_landmarks)

            for hand_idx, (hand_landmarks, handedness) in enumerate(
                zip(results.multi_hand_landmarks, results.multi_handedness)
            ):
                # Extract keypoints
                keypoints = []
                for landmark in hand_landmarks.landmark:
                    # Keypoints are normalized (0-1)
                    keypoints.append([landmark.x, landmark.y, landmark.z])

                keypoints = np.array(keypoints, dtype=np.float32)

                detections['keypoints'].append(keypoints)
                detections['hands'].append(hand_landmarks)
                detections['handedness'].append(handedness.classification[0].label)

        return detections

    def get_hand_center(self, keypoints: np.ndarray) -> np.ndarray:
        """Get center of hand (average of all keypoints).

        Args:
            keypoints: Hand keypoints (21, 3)

        Returns:
            Center coordinates [x, y, z] normalized
        """
        return np.mean(keypoints, axis=0)

    def get_palm_center(self, keypoints: np.ndarray) -> np.ndarray:
        """Get palm center (average of wrist and middle knuckles).

        Args:
            keypoints: Hand keypoints (21, 3)

        Returns:
            Palm center coordinates [x, y, z] normalized
        """
        palm_indices = [0, 1, 5, 9, 13, 17]  # Wrist and knuckles
        return np.mean(keypoints[palm_indices], axis=0)

    def get_finger_tips(self, keypoints: np.ndarray) -> Dict[str, np.ndarray]:
        """Get positions of finger tips.

        Args:
            keypoints: Hand keypoints (21, 3)

        Returns:
            Dictionary with finger tip positions
        """
        return {
            'thumb': keypoints[self.THUMB_TIP],
            'index': keypoints[self.INDEX_TIP],
            'middle': keypoints[self.MIDDLE_TIP],
            'ring': keypoints[self.RING_TIP],
            'pinky': keypoints[self.PINKY_TIP],
        }

    def is_hand_open(self, keypoints: np.ndarray, threshold: float = 0.1) -> bool:
        """Determine if hand is open based on finger positions.

        Args:
            keypoints: Hand keypoints (21, 3)
            threshold: Distance threshold

        Returns:
            True if hand is open
        """
        palm = self.get_palm_center(keypoints)
        finger_tips = self.get_finger_tips(keypoints)

        # Check if fingers are extended (far from palm)
        open_count = 0
        for tip in finger_tips.values():
            distance = np.linalg.norm(tip - palm)
            if distance > threshold:
                open_count += 1

        return open_count >= 3

    def is_hand_closed(self, keypoints: np.ndarray, threshold: float = 0.08) -> bool:
        """Determine if hand is closed based on finger positions.

        Args:
            keypoints: Hand keypoints (21, 3)
            threshold: Distance threshold

        Returns:
            True if hand is closed
        """
        return not self.is_hand_open(keypoints, threshold)

    def get_hand_orientation(self, keypoints: np.ndarray) -> str:
        """Determine hand orientation (palm up, down, side).

        Args:
            keypoints: Hand keypoints (21, 3)

        Returns:
            Orientation string ('palm_up', 'palm_down', 'side')
        """
        # Simple heuristic based on Z-coordinates
        palm = keypoints[self.WRIST]
        middle_tip = keypoints[self.MIDDLE_TIP]

        z_diff = middle_tip[2] - palm[2]

        if abs(z_diff) < 0.05:
            return 'side'
        elif z_diff > 0.05:
            return 'palm_up'
        else:
            return 'palm_down'

    def denormalize_keypoints(self, keypoints: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
        """Convert normalized keypoints to pixel coordinates.

        Args:
            keypoints: Normalized keypoints (21, 3) with values in [0, 1]
            image_shape: Image shape (height, width)

        Returns:
            Keypoints in pixel coordinates
        """
        kp_px = keypoints.copy()
        kp_px[:, 0] *= image_shape[1]  # width
        kp_px[:, 1] *= image_shape[0]  # height
        return kp_px

    def draw_hand(self, frame: np.ndarray, keypoints: np.ndarray, handedness: str = 'Unknown') -> np.ndarray:
        """Draw hand keypoints and skeleton on frame.

        Args:
            frame: Input frame
            keypoints: Hand keypoints (21, 3) normalized
            handedness: Hand type ('Right' or 'Left')

        Returns:
            Frame with drawn hand
        """
        frame_viz = frame.copy()
        h, w = frame.shape[:2]

        # Denormalize keypoints
        kp_px = self.denormalize_keypoints(keypoints, (h, w))

        # Draw keypoints
        for idx, (x, y, z) in enumerate(kp_px):
            cv2.circle(frame_viz, (int(x), int(y)), 3, (0, 255, 0), -1)

        # Draw skeleton connections
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (5, 9), (9, 13), (13, 17),  # Palm connections
        ]

        for start, end in connections:
            x1, y1, _ = kp_px[start]
            x2, y2, _ = kp_px[end]
            cv2.line(frame_viz, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)

        # Draw label
        palm_center = self.get_palm_center(keypoints)
        palm_px = self.denormalize_keypoints(palm_center.reshape(1, 3), (h, w))[0]
        cv2.putText(frame_viz, handedness, (int(palm_px[0]), int(palm_px[1]) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return frame_viz

    def draw_detections(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        """Draw all detected hands on frame.

        Args:
            frame: Input frame
            detections: Detection results from detect()

        Returns:
            Frame with drawn detections
        """
        frame_viz = frame.copy()

        for keypoints, handedness in zip(detections['keypoints'], detections['handedness']):
            frame_viz = self.draw_hand(frame_viz, keypoints, handedness)

        return frame_viz
