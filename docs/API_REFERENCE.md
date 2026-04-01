# API Reference

## GraspingAssistant (main_pipeline.py)

Main class for running the grasping assistance system.

### Constructor

```python
GraspingAssistant(config_path: str = 'config.yaml', enable_gpu: bool = True)
```

**Parameters**:
- `config_path`: Path to configuration YAML file
- `enable_gpu`: Whether to use GPU acceleration (falls back to CPU if unavailable)

**Attributes**:
- `detector`: ObjectDetector instance
- `hand_tracker`: HandTracker instance
- `spatial_analyzer`: SpatialAnalyzer instance
- `audio_guide`: AudioGuide instance
- `target_object`: Currently set target object name
- `is_running`: Flag indicating if system is running

### Methods

#### `set_target_object(object_name: str) -> bool`

Set the target object for grasping.

**Parameters**:
- `object_name`: Name of target object (e.g., 'bottle', 'cup', 'phone')

**Returns**: `True` if valid, `False` otherwise

**Example**:
```python
assistant = GraspingAssistant()
if assistant.set_target_object('bottle'):
    print("Target set successfully")
else:
    print("Invalid object")
```

#### `process_frame(frame: np.ndarray) -> Dict`

Process a single frame.

**Parameters**:
- `frame`: Input frame in BGR format (from OpenCV)

**Returns**: Dictionary with keys:
- `frame`: Original input frame
- `detection`: Detection results (bbox, confidence, class)
- `hand_tracking`: Hand tracking results (keypoints, handedness)
- `spatial_analysis`: Spatial analysis results
- `guidance`: Generated guidance string
- `latency_ms`: Frame processing latency in milliseconds
- `success`: Whether processing was successful

**Example**:
```python
import cv2

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
results = assistant.process_frame(frame)
print(f"Guidance: {results['guidance']}")
print(f"Latency: {results['latency_ms']:.1f}ms")
```

#### `run_camera_stream(camera_id: int = 0, visualize: bool = True) -> None`

Run real-time camera stream processing.

**Parameters**:
- `camera_id`: Camera device ID (default: 0)
- `visualize`: Whether to display visualization (default: True)

**Controls**:
- `q`: Quit
- `r`: Reset guidance policy

**Example**:
```python
assistant.set_target_object('bottle')
assistant.run_camera_stream(camera_id=0, visualize=True)
```

#### `process_video(video_path: str, target_object: str, visualize: bool = True) -> Dict`

Process video file.

**Parameters**:
- `video_path`: Path to video file
- `target_object`: Target object to detect
- `visualize`: Whether to display visualization

**Returns**: Dictionary with statistics:
- `total_frames`: Total frames processed
- `success_frames`: Frames with successful detection
- `success_rate`: Success rate [0, 1]
- `avg_latency_ms`: Average latency in milliseconds
- `avg_fps`: Average frames per second

**Example**:
```python
stats = assistant.process_video('video.mp4', 'bottle', visualize=True)
print(f"Success rate: {stats['success_rate']:.2%}")
```

#### `visualize_results(frame: np.ndarray, results: Dict) -> np.ndarray`

Create visualization of processing results.

**Parameters**:
- `frame`: Input frame
- `results`: Processing results from `process_frame()`

**Returns**: Visualization frame with:
- Bounding boxes for detected objects
- Hand keypoints and skeleton
- Spatial analysis visualization
- Guidance text
- FPS counter

**Example**:
```python
results = assistant.process_frame(frame)
frame_viz = assistant.visualize_results(frame, results)
cv2.imshow("Results", frame_viz)
```

#### `shutdown() -> None`

Shutdown the system and cleanup resources.

**Example**:
```python
assistant.shutdown()
```

#### `get_performance_stats() -> Dict`

Get performance statistics.

**Returns**: Dictionary with:
- `avg_fps`: Average frames per second
- `avg_latency_ms`: Average latency
- `avg_detection_ms`: Average detection time
- `avg_tracking_ms`: Average tracking time

**Example**:
```python
stats = assistant.get_performance_stats()
print(f"FPS: {stats['avg_fps']:.1f}")
```

---

## ObjectDetector (object_detector.py)

YOLOv5-based object detection.

### Constructor

```python
ObjectDetector(model_name: str = 'yolov5s', device: str = 'cuda', confidence: float = 0.5)
```

### Methods

#### `detect(frame: np.ndarray, target_class: Optional[str] = None) -> Dict`

Detect objects in frame.

**Parameters**:
- `frame`: Input frame (BGR)
- `target_class`: Optional specific class to filter

**Returns**: Dictionary with:
- `boxes`: Array of bounding boxes [x1, y1, x2, y2]
- `confidences`: Confidence scores
- `classes`: Class IDs
- `class_names`: Class names
- `has_target`: Whether target class was found
- `frame_shape`: Image shape

#### `get_target_detection(detections: Dict, target_class: str) -> Optional[Tuple]`

Get target object detection with highest confidence.

**Returns**: Tuple of (bbox, confidence) or None

#### `draw_detections(frame: np.ndarray, detections: Dict, target_class: Optional[str] = None) -> np.ndarray`

Draw detections on frame with bounding boxes.

---

## HandTracker (hand_tracker.py)

MediaPipe-based hand tracking.

### Constructor

```python
HandTracker(max_hands: int = 2, detection_confidence: float = 0.7, tracking_confidence: float = 0.5)
```

### Methods

#### `detect(frame: np.ndarray) -> Dict`

Detect hands in frame.

**Returns**: Dictionary with:
- `keypoints`: List of (21, 3) keypoint arrays (normalized)
- `handedness`: List of hand types ('Left'/'Right')
- `num_hands`: Number of detected hands
- `frame_shape`: Image shape

#### `is_hand_open(keypoints: np.ndarray, threshold: float = 0.1) -> bool`

Determine if hand is open.

#### `is_hand_closed(keypoints: np.ndarray, threshold: float = 0.08) -> bool`

Determine if hand is closed.

#### `get_hand_orientation(keypoints: np.ndarray) -> str`

Get hand orientation.

**Returns**: 'palm_up', 'palm_down', or 'side'

#### `draw_hand(frame: np.ndarray, keypoints: np.ndarray, handedness: str = 'Unknown') -> np.ndarray`

Draw hand skeleton on frame.

---

## SpatialAnalyzer (spatial_analyzer.py)

Spatial relationship analysis between hand and object.

### Constructor

```python
SpatialAnalyzer(distance_threshold_near: float = 0.15, distance_threshold_far: float = 1.0)
```

### Methods

#### `analyze(hand_keypoints: np.ndarray, object_bbox: Tuple, image_shape: Tuple) -> Dict`

Comprehensive spatial analysis.

**Returns**: Dictionary with:
- `hand_center`: Normalized hand position
- `object_center`: Normalized object position
- `distance_2d`: 2D distance (normalized)
- `distance_3d`: 3D distance estimate
- `direction`: Direction string
- `alignment`: Alignment scores (horizontal, vertical)
- `is_near`: Whether object is in reach
- `is_trackable`: Whether object is within tracking range

#### `get_movement_instructions(analysis: Dict, movement_threshold: float = 0.05) -> str`

Generate movement instructions.

**Returns**: Instruction string (e.g., "Move left and forward")

#### `predict_grasp_readiness(analysis: Dict, hand_state: Optional[Dict] = None) -> Dict`

Predict if hand is ready to grasp.

---

## AudioGuide (audio_guide.py)

Text-to-speech audio guidance.

### Constructor

```python
AudioGuide(engine: str = 'pyttsx3', language: str = 'en', speed: float = 1.0, volume: float = 0.9)
```

### Methods

#### `speak(text: str, wait: bool = False) -> None`

Queue text for speech output.

**Parameters**:
- `text`: Text to speak
- `wait`: Whether to block until speech completes

#### `guide_movement(direction: str) -> None`

Audio movement guidance.

**Parameters**:
- `direction`: 'left', 'right', 'up', 'down', 'aligned'

#### `guide_distance(distance: float, threshold_near: float = 0.15) -> None`

Audio distance feedback.

#### `guide_hand_control(instruction: str) -> None`

Audio hand control instructions.

**Parameters**:
- `instruction`: 'open', 'close', 'lower', 'raise', 'spread'

#### `guide_object_detected(object_name: str) -> None`

Announce object detection.

#### `guide_success() -> None`

Announce successful grasp.

#### `stop() -> None`

Stop audio system.

---

## Utility Functions (utils.py)

### Configuration Loading

```python
load_config(config_path: str) -> ConfigSettings
```

Load configuration from YAML file.

### Object Classes

```python
load_object_classes(classes_path: str) -> Dict
```

Load object class definitions from JSON.

### Logging

```python
setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger
```

Setup logging configuration.

### Math Utilities

```python
calculate_distance(point1: np.ndarray, point2: np.ndarray) -> float
calculate_angle(point1: np.ndarray, point2: np.ndarray, origin: np.ndarray) -> float
normalize_coordinates(point: np.ndarray, image_shape: tuple) -> np.ndarray
denormalize_coordinates(point: np.ndarray, image_shape: tuple) -> np.ndarray
get_direction_string(dx: float, dy: float, threshold: float = 0.05) -> str
```

### Performance Monitoring

```python
class PerformanceMonitor:
    def add_frame_time(self, time_ms: float)
    def add_detection_time(self, time_ms: float)
    def add_tracking_time(self, time_ms: float)
    def add_latency(self, time_ms: float)
    def get_average_fps(self) -> float
    def get_average_latency(self) -> float
    def get_summary(self) -> Dict[str, float]
```

---

## Configuration File Format (config.yaml)

Key configuration options:

```yaml
# Object detection
model:
  detection_model: 'yolov5s'
  confidence_threshold: 0.5

# Camera input
camera:
  resolution: [640, 480]
  fps: 30

# Hand tracking
hand_tracking:
  max_hands: 2
  detection_confidence: 0.7

# Spatial analysis
spatial:
  distance_threshold_near: 0.15
  distance_threshold_far: 1.0

# Audio guidance
audio:
  engine: 'pyttsx3'
  speed: 1.0
  volume: 0.9

# Logging
logging:
  level: 'INFO'
  log_file: 'logs/system.log'
```

---

## Constants and Enums

### Hand Keypoint Indices

```python
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
```

### Direction Values

- 'left', 'right', 'up', 'down'
- 'upper_left', 'upper_right', 'lower_left', 'lower_right'
- 'aligned'

### Hand States

- Handedness: 'Left', 'Right'
- Orientation: 'palm_up', 'palm_down', 'side'
- Status: 'open', 'closed'

