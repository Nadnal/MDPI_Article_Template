# User Guide

## Quick Start

### Installation

1. **Prerequisites**:
   ```bash
   Python 3.8 or higher
   pip package manager
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify Installation**:
   ```bash
   python -c "import torch; import cv2; import mediapipe; print('All modules loaded successfully')"
   ```

### Running the System

#### Option 1: Real-time Camera Demo

```bash
python demo.py camera
```

You'll be prompted to:
1. Select target object (bottle, cup, phone, etc.)
2. The system will start processing camera frames
3. Audio instructions will guide your hand

**Keyboard Controls**:
- `q`: Quit application
- `r`: Reset guidance policy

#### Option 2: Process Video File

```bash
python demo.py video path/to/video.mp4
```

The system will process the video file and display results with statistics.

#### Option 3: Process Image File

```bash
python demo.py image path/to/image.jpg
```

Process a single image and save results.

---

## System Components Overview

### What the System Does

1. **Detects Objects**: Uses YOLOv5 to find target objects in the scene
2. **Tracks Hands**: Uses MediaPipe to detect and track hand position
3. **Analyzes Spatial Relationships**: Calculates distance and direction between hand and object
4. **Provides Audio Guidance**: Generates clear, actionable instructions

### Example Interaction

```
User:    "Help me pick up the bottle"
System:  [Detects bottle]
         "Bottle detected. Your hand is to the left. Move right..."
User:    [Moves hand right]
System:  "Move closer... move forward... open your hand..."
User:    [Opens hand]
System:  "Close your hand. Success!"
```

---

## Configuration Guide

### Editing config.yaml

The system behavior can be customized via `config.yaml`:

#### Detection Settings

```yaml
model:
  detection_model: 'yolov5s'  # Model size: n (nano), s (small), m (medium)
  confidence_threshold: 0.5    # Lower = more detections, but more false positives
  device: 'cuda'               # Use 'cpu' if GPU unavailable
```

**Guidelines**:
- Use smaller models (yolov5n) for faster inference
- Lower confidence threshold if missing targets
- Increase if detecting too many false positives

#### Hand Tracking Settings

```yaml
hand_tracking:
  max_hands: 2              # Maximum hands to track simultaneously
  detection_confidence: 0.7 # Hand detection threshold
  tracking_confidence: 0.5  # Hand tracking threshold
```

**Guidelines**:
- Lower detection_confidence for challenging lighting
- Increase tracking_confidence to avoid losing hands
- Keep max_hands = 1 or 2 for performance

#### Spatial Analysis Settings

```yaml
spatial:
  distance_threshold_near: 0.15  # Distance considered "in reach"
  distance_threshold_far: 1.0    # Maximum tracking distance
```

**Guidelines**:
- Adjust based on camera distance from target
- Typical range: 0.1-0.25 meters for "near"

#### Audio Settings

```yaml
audio:
  engine: 'pyttsx3'    # TTS engine
  language: 'en'       # Language code
  speed: 1.0           # Speech rate (0.5-2.0)
  volume: 0.9          # Output volume (0-1)
  enable_audio: true   # Enable/disable audio
```

**Guidelines**:
- Increase speed for faster-paced guidance
- Decrease if guidance is too fast to follow

#### Camera Settings

```yaml
camera:
  resolution: [640, 480]  # Input resolution
  fps: 30                 # Target frames per second
  camera_id: 0            # Camera device ID
```

**Guidelines**:
- Higher resolution = better accuracy but slower
- Lower FPS if CPU usage is high

---

## Troubleshooting

### Issue: Low Detection Accuracy

**Symptoms**: System frequently fails to detect target object

**Solutions**:
1. Improve lighting conditions
2. Lower `confidence_threshold` in config.yaml
3. Try a larger detection model (yolov5m instead of yolov5s)
4. Ensure object is fully visible in camera view

### Issue: Hand Tracking Fails

**Symptoms**: System loses hand position frequently

**Solutions**:
1. Ensure hand is fully visible to camera
2. Avoid extreme hand angles (palm facing away)
3. Lower `detection_confidence` in config.yaml
4. Check camera focus and lighting

### Issue: High Latency

**Symptoms**: Audio guidance is delayed relative to movement

**Solutions**:
1. Lower camera resolution in config.yaml
2. Use smaller detection model (yolov5n)
3. Increase `skip_frames` setting
4. Ensure GPU is available and being used
5. Close other GPU-intensive applications

### Issue: Audio Not Playing

**Symptoms**: No audio output

**Solutions**:
1. Check system audio volume
2. Verify `enable_audio: true` in config.yaml
3. Check audio device settings
4. Run test: `python -c "import pyttsx3; pyttsx3.init().say('test'); pyttsx3.init().runAndWait()"`

### Issue: GPU Not Being Used

**Symptoms**: CPU usage high, GPU idle

**Solutions**:
1. Verify CUDA installation: `python -c "import torch; print(torch.cuda.is_available())"`
2. Check if correct CUDA version installed
3. Ensure PyTorch is built with CUDA support
4. Fall back to CPU: Set `enable_gpu: false`

### Issue: Memory Issues

**Symptoms**: Out of memory errors

**Solutions**:
1. Use smaller model: yolov5n instead of yolov5s
2. Lower camera resolution
3. Close other applications
4. Reduce `max_hands` in hand tracking config

---

## Advanced Usage

### Custom Object Classes

To add custom objects:

1. Edit `object_classes.json`:
```json
{
  "common_objects": {
    "custom_object": {
      "coco_id": 50,
      "description": "Custom object",
      "typical_height": 0.2,
      "grip_type": "cylindrical"
    }
  }
}
```

2. Use in code:
```python
assistant.set_target_object('custom_object')
```

### Programmatic Usage

```python
from main_pipeline import GraspingAssistant
import cv2

# Initialize
assistant = GraspingAssistant(config_path='config.yaml')
assistant.set_target_object('bottle')

# Process frames
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = assistant.process_frame(frame)

    # Use results
    if results['success']:
        print(f"Guidance: {results['guidance']}")
        print(f"Distance: {results['spatial_analysis']['distance_2d']:.3f}")

    # Visualize
    frame_viz = assistant.visualize_results(frame, results)
    cv2.imshow("Grasping Assistant", frame_viz)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

assistant.shutdown()
cap.release()
cv2.destroyAllWindows()
```

### Performance Optimization

For real-time performance on edge devices:

```python
# Use smaller model
assistant.detector.model = torch.hub.load('ultralytics/yolov5', 'yolov5n')

# Reduce hand tracking
assistant.hand_tracker = HandTracker(max_hands=1, detection_confidence=0.8)

# Skip frames
config.performance.skip_frames = 2

# Lower resolution
config.camera.resolution = [320, 240]
```

### Logging and Debugging

Enable detailed logging:

```yaml
logging:
  level: 'DEBUG'  # Changed from INFO to DEBUG
  log_file: 'logs/debug.log'
```

Then check logs:
```bash
tail -f logs/debug.log
```

---

## Performance Expectations

### Hardware Requirements

**Minimum**:
- CPU: Quad-core (Intel i5 or equivalent)
- RAM: 4GB
- Storage: 2GB free (for models)

**Recommended**:
- CPU: 6+ cores
- GPU: NVIDIA with CUDA support (4GB+ VRAM)
- RAM: 8GB+
- Storage: 5GB free

### Expected Performance

| Hardware | FPS | Latency | Model |
|----------|-----|---------|-------|
| CPU only | 5-10 | 100-200ms | yolov5n |
| GPU (GTX 1060) | 20-25 | 40-60ms | yolov5s |
| GPU (RTX 2080) | 30-35 | 30-40ms | yolov5m |

---

## Safety Considerations

### For Visually Impaired Users

1. **Testing**: Always test in controlled environments first
2. **Supervision**: Have sighted supervision during initial use
3. **Familiarization**: Allow time to learn system behavior
4. **Feedback**: Provide feedback on accuracy and usability
5. **Failsafes**: Have manual alternatives available

### Hardware Safety

1. Ensure camera is securely mounted
2. Use proper power management
3. Avoid exposing device to extreme temperatures
4. Keep audio volume at safe levels

---

## Getting Help

### Common Questions

**Q: Can I use my phone camera?**
A: Yes, if you can connect it via USB. Set appropriate camera_id in config.

**Q: Does it work with multiple hands?**
A: Yes, set `max_hands: 2` in config, but system will guide the first tracked hand.

**Q: Can I add new objects?**
A: The YOLOv5 model supports 80 COCO classes. Custom training required for others.

**Q: Is the system real-time?**
A: Yes, 30 FPS is achievable on modern GPUs.

### Reporting Issues

Document:
- Operating system and hardware
- Steps to reproduce
- Error messages or logs
- Attached screenshots/videos

---

## Further Resources

- Architecture documentation: [ARCHITECTURE.md](ARCHITECTURE.md)
- API Reference: [API_REFERENCE.md](API_REFERENCE.md)
- PyTorch docs: https://pytorch.org/
- MediaPipe docs: https://google.github.io/mediapipe/
- YOLOv5 docs: https://github.com/ultralytics/yolov5

---

**Last Updated**: March 2026
**Version**: 1.0.0

