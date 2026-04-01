"""Main grasping assistance pipeline."""

import cv2
import numpy as np
from typing import Any, Dict
import time

from utils import load_config, load_object_classes, setup_logging, PerformanceMonitor
from object_detector import ObjectDetector
from hand_tracker import HandTracker
from spatial_analyzer import SpatialAnalyzer
from audio_guide import AudioGuide, GuidancePolicy
from github_vision_fallback import GithubVisionFallback


class GraspingAssistant:
    """Main grasping assistance system."""

    def __init__(self, config_path: str = 'config.yaml', enable_gpu: bool = True):
        """Initialize grasping assistant.

        Args:
            config_path: Path to configuration file
            enable_gpu: Whether to use GPU acceleration
        """
        # Load configuration
        self.config = load_config(config_path)
        self.object_classes = load_object_classes('object_classes.json')

        # Setup logging
        self.logger = setup_logging(
            log_level=self.config.logging['level'],
            log_file=self.config.logging.get('log_file')
        )

        self.logger.info("Initializing Grasping Assistant")

        # Initialize components
        device = 'cuda' if enable_gpu else 'cpu'

        self.detector = ObjectDetector(
            model_name=self.config.model['detection_model'],
            device=device,
            confidence=self.config.model['confidence_threshold']
        )

        self.hand_tracker = HandTracker(
            max_hands=self.config.hand_tracking['max_hands'],
            detection_confidence=self.config.hand_tracking['detection_confidence'],
            tracking_confidence=self.config.hand_tracking['tracking_confidence']
        )

        self.spatial_analyzer = SpatialAnalyzer(
            distance_threshold_near=self.config.spatial['distance_threshold_near'],
            distance_threshold_far=self.config.spatial['distance_threshold_far'],
            touch_margin_px=self.config.spatial.get('touch_margin_px', 20),
            touch_min_points=self.config.spatial.get('touch_min_points', 2),
        )

        self.audio_guide = AudioGuide(
            engine=self.config.audio['engine'],
            language=self.config.audio['language'],
            speed=self.config.audio['speed'],
            volume=self.config.audio['volume']
        )

        self.guidance_policy = GuidancePolicy(self.audio_guide)

        fallback_cfg = getattr(self.config, 'vision_fallback', {})
        if not isinstance(fallback_cfg, dict):
            fallback_cfg = {}
        self.vision_fallback = GithubVisionFallback(fallback_cfg, logger=self.logger)

        # State variables
        self.target_object = None
        self.is_running = False
        self.frame_count = 0
        self.target_acquired = False
        self.success_announced = False
        self.touch_frame_count = 0
        self.touch_consecutive_frames = int(self.config.spatial.get('touch_consecutive_frames', 2))
        self.touch_requires_closed_hand = bool(self.config.spatial.get('touch_requires_closed_hand', True))
        self.touch_max_distance_norm = float(self.config.spatial.get('touch_max_distance_norm', 0.20))
        self.touch_gate_mode = str(self.config.spatial.get('touch_gate_mode', 'hybrid')).lower()
        self.touch_min_fingertips = int(self.config.spatial.get('touch_min_fingertips', 2))
        self.touch_min_points_success = int(self.config.spatial.get('touch_min_points_success', 4))
        self.touch_min_inside_ratio = float(self.config.spatial.get('touch_min_inside_ratio', 0.20))
        self.missed_target_frames = 0
        self.cloud_trigger_missed_frames = int(fallback_cfg.get('trigger_missed_frames', 6))
        self.cloud_always_run_targets = {
            str(x).lower() for x in fallback_cfg.get('always_run_targets', ['powerbank'])
        }

        # Performance monitoring
        self.perf_monitor = PerformanceMonitor()

        self.logger.info("Grasping Assistant initialized successfully")

    def set_target_object(self, object_name: str) -> bool:
        """Set target object for grasping.

        Args:
            object_name: Name of target object (e.g., 'bottle', 'cup')

        Returns:
            True if object is valid, False otherwise
        """
        valid_objects = list(self.object_classes['common_objects'].keys())

        if object_name.lower() in valid_objects:
            self.target_object = object_name.lower()
            self.target_acquired = False
            self.success_announced = False
            self.touch_frame_count = 0
            self.missed_target_frames = 0
            self.guidance_policy.reset()
            self.logger.info(f"Target object set to: {self.target_object}")
            self.audio_guide.confirm_target(self.target_object)
            return True
        else:
            self.logger.warning(f"Invalid target object: {object_name}")
            self.logger.info(f"Valid objects: {valid_objects}")
            return False

    def process_frame(self, frame: np.ndarray) -> Dict:
        """Process a single frame.

        Args:
            frame: Input frame (BGR format)

        Returns:
            Dictionary with processing results
        """
        start_time = time.time()

        frame_h, frame_w = frame.shape[:2]
        results: Dict[str, Any] = {
            'frame': frame,
            'detection': None,
            'hand_tracking': None,
            'spatial_analysis': None,
            'guidance': None,
            'success': False,
            'acquired': False,
        }

        # Object detection
        det_start = time.time()
        detections = self.detector.detect(frame, target_class=self.target_object)
        det_time = (time.time() - det_start) * 1000
        self.perf_monitor.add_detection_time(det_time)

        target_visible = False
        detection_source = 'local'
        target_detection = None

        if not detections['boxes'].size == 0 and detections['has_target']:
            target_detection = self.detector.get_target_detection(detections, self.target_object)

        # Local and cloud backup can run in parallel; local detection still has priority.
        if self.vision_fallback.enabled and self.target_object:
            should_submit = False
            if self.target_object in self.cloud_always_run_targets:
                should_submit = True
            elif target_detection is None and self.missed_target_frames >= max(0, self.cloud_trigger_missed_frames):
                should_submit = True
            if should_submit:
                self.vision_fallback.submit(frame, self.target_object)

        if target_detection is None and self.vision_fallback.enabled and self.target_object:
            cloud_hit = self.vision_fallback.get_latest_hit(self.target_object)
            if cloud_hit:
                cloud_bbox = self.vision_fallback.denormalize_bbox(cloud_hit.get('bbox_norm'), frame.shape)
                if cloud_bbox is not None:
                    target_detection = (cloud_bbox, float(cloud_hit.get('confidence', 0.5)))
                    detection_source = 'github_models_vision'

        if target_detection:
            target_visible = True
            self.missed_target_frames = 0
            bbox, confidence = target_detection
            results['detection'] = {
                'bbox': bbox,
                'confidence': float(confidence),
                'class': self.target_object,
                'source': detection_source,
            }

            # Hand tracking
            track_start = time.time()
            hand_detections = self.hand_tracker.detect(frame)
            track_time = (time.time() - track_start) * 1000
            self.perf_monitor.add_tracking_time(track_time)

            if hand_detections['num_hands'] > 0:
                results['hand_tracking'] = hand_detections

                # Spatial analysis
                hand_keypoints = hand_detections['keypoints'][0]
                analysis = self.spatial_analyzer.analyze(
                    hand_keypoints, bbox, (frame_h, frame_w)
                )

                hand_state = {
                    'is_open': self.hand_tracker.is_hand_open(hand_keypoints),
                    'is_closed': self.hand_tracker.is_hand_closed(hand_keypoints),
                    'orientation': self.hand_tracker.get_hand_orientation(hand_keypoints),
                }
                analysis['grasp_ready'] = self.spatial_analyzer.predict_grasp_readiness(
                    analysis,
                    hand_state=hand_state,
                )
                analysis['location_feedback'] = (
                    f"{self.target_object}在{analysis.get('clock_direction_person', analysis['clock_direction'])}点钟方向，{analysis['distance_text']}"
                )
                results['spatial_analysis'] = analysis

                # End current round when touch is stable for N frames.
                touching_now = bool(analysis.get('touch_detected', False))

                fingertip_touch = int(analysis.get('touch_fingertip_inside', 0)) >= max(1, self.touch_min_fingertips)
                if self.touch_gate_mode == 'closed_hand':
                    gesture_ok = bool(hand_state.get('is_closed', False))
                elif self.touch_gate_mode == 'touch_only':
                    gesture_ok = fingertip_touch
                else:
                    # hybrid: either closed-hand grasp posture or clear fingertip contact.
                    gesture_ok = bool(hand_state.get('is_closed', False)) or fingertip_touch

                # Backward compatibility switch for older config.
                if self.touch_requires_closed_hand and self.touch_gate_mode != 'closed_hand':
                    gesture_ok = gesture_ok and bool(hand_state.get('is_closed', False))

                touching_now = touching_now and gesture_ok
                touching_now = touching_now and float(analysis.get('distance_2d', 1.0)) <= self.touch_max_distance_norm

                # Extra stability gate: avoid instant success from transient hand-edge hits.
                points_inside = int(analysis.get('touch_points_inside', 0))
                required_points = int(analysis.get('touch_required_points', 1))
                inside_ratio = points_inside / 21.0
                min_points_gate = max(required_points, self.touch_min_points_success)
                touching_now = touching_now and (points_inside >= min_points_gate)
                touching_now = touching_now and (inside_ratio >= self.touch_min_inside_ratio)
                if touching_now:
                    self.touch_frame_count += 1
                else:
                    self.touch_frame_count = 0

                acquired_now = self.touch_frame_count >= max(1, self.touch_consecutive_frames)
                if acquired_now:
                    self.target_acquired = True
                    results['acquired'] = True
                    results['success'] = True
                    if not self.success_announced:
                        # Clear pending location prompts to avoid delayed repeat after success.
                        self.audio_guide.clear_queue()
                        self.audio_guide.guide_success()
                        self.success_announced = True
                    results['guidance'] = "已触碰目标，抓取成功" if self.audio_guide.language.startswith('zh') else "Target touched, grasp successful"
                else:
                    # Generate guidance
                    guidance = self.guidance_policy.generate_guidance(
                        analysis,
                        hand_state,
                        {
                            'detected': True,
                            'target_name': self.target_object,
                            'location_feedback': analysis['location_feedback'],
                        }
                    )
                    results['guidance'] = guidance
                    results['success'] = True
            else:
                self.touch_frame_count = 0
        else:
            self.missed_target_frames += 1

        if not target_visible:
            self.touch_frame_count = 0

        # Frame processing time
        frame_time = (time.time() - start_time) * 1000
        self.perf_monitor.add_frame_time(frame_time)
        results['latency_ms'] = frame_time

        return results

    def visualize_results(self, frame: np.ndarray, results: Dict) -> np.ndarray:
        """Visualize processing results on frame.

        Args:
            frame: Input frame
            results: Processing results from process_frame()

        Returns:
            Visualization frame
        """
        frame_viz = frame.copy()

        # Draw detections
        if results['detection']:
            detections_obj = {'boxes': np.array([results['detection']['bbox']]),
                             'confidences': np.array([results['detection']['confidence']]),
                             'classes': [0],
                             'class_names': [results['detection']['class']],
                             'frame_shape': frame.shape}
            frame_viz = self.detector.draw_detections(frame_viz, detections_obj, self.target_object)

        # Draw hand tracking
        if results['hand_tracking']:
            frame_viz = self.hand_tracker.draw_detections(frame_viz, results['hand_tracking'])

        # Draw spatial analysis
        if results['spatial_analysis']:
            frame_viz = self.spatial_analyzer.draw_analysis(frame_viz, results['spatial_analysis'])

        # Draw guidance text
        if results['guidance']:
            h, w = frame_viz.shape[:2]
            guidance_text = f"Guidance: {results['guidance']}"
            cv2.putText(frame_viz, guidance_text, (10, h - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Draw FPS
        fps = self.perf_monitor.get_average_fps()
        cv2.putText(frame_viz, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return frame_viz

    def run_camera_stream(self, camera_id: int = 0, visualize: bool = True) -> Dict[str, Any]:
        """Run real-time camera stream.

        Args:
            camera_id: Camera device ID
            visualize: Whether to display visualization

        Returns:
            Session result with stop reason and acquired status
        """
        if not self.target_object:
            self.logger.error("Target object not set. Use set_target_object() first.")
            return {'acquired': False, 'reason': 'target_not_set'}

        self.logger.info(f"Starting camera stream (camera_id={camera_id})")
        self.is_running = True
        stop_reason = 'user_quit'

        cap = cv2.VideoCapture(camera_id)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera['resolution'][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera['resolution'][1])
        cap.set(cv2.CAP_PROP_FPS, self.config.camera['fps'])

        window_name = "Grasping Assistant"
        if visualize:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame
                results = self.process_frame(frame)

                # Visualize
                if visualize:
                    frame_viz = self.visualize_results(frame, results)
                    cv2.imshow(window_name, frame_viz)

                # Stop automatically after successful grasp to avoid repeated location broadcasting.
                if results.get('acquired'):
                    stop_reason = 'acquired'
                    break

                # Handle keyboard
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    stop_reason = 'user_quit'
                    break
                elif key == ord('r'):
                    self.guidance_policy.reset()

                self.frame_count += 1

        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
            stop_reason = 'keyboard_interrupt'
        finally:
            # Release camera/UI resources first so UI does not appear frozen during shutdown.
            cap.release()
            if visualize:
                cv2.destroyAllWindows()
            self.shutdown()

        return {'acquired': self.target_acquired, 'reason': stop_reason}

    def process_video(self, video_path: str, target_object: str, visualize: bool = True) -> Dict:
        """Process video file.

        Args:
            video_path: Path to video file
            target_object: Target object to detect
            visualize: Whether to display visualization

        Returns:
            Processing statistics
        """
        self.set_target_object(target_object)
        self.logger.info(f"Processing video: {video_path}")

        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        success_frames = 0
        total_latency = 0

        window_name = "Video Processing"
        if visualize:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame
                results = self.process_frame(frame)
                frame_count += 1

                if results['success']:
                    success_frames += 1

                total_latency += results['latency_ms']

                # Visualize
                if visualize:
                    frame_viz = self.visualize_results(frame, results)
                    cv2.imshow(window_name, frame_viz)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        finally:
            cap.release()
            if visualize:
                cv2.destroyAllWindows()

        # Calculate statistics
        stats = {
            'total_frames': frame_count,
            'success_frames': success_frames,
            'success_rate': success_frames / frame_count if frame_count > 0 else 0,
            'avg_latency_ms': total_latency / frame_count if frame_count > 0 else 0,
            'avg_fps': self.perf_monitor.get_average_fps(),
        }

        self.logger.info(f"Video processing complete: {stats}")
        return stats

    def shutdown(self):
        """Shutdown the system."""
        self.logger.info("Shutting down Grasping Assistant")
        self.is_running = False
        self.vision_fallback.shutdown()
        self.audio_guide.stop()
        perf_summary = self.perf_monitor.get_summary()
        self.logger.info(f"Performance Summary: {perf_summary}")

    def get_performance_stats(self) -> Dict:
        """Get performance statistics.

        Returns:
            Dictionary with performance metrics
        """
        return self.perf_monitor.get_summary()
