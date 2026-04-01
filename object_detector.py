"""Object detection module with robust Ultralytics backend."""

import cv2
import torch
import numpy as np
from typing import Dict, Tuple, Optional
import logging

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional runtime dependency
    YOLO = None


class ObjectDetector:
    """Object detector wrapper.

    Preference order:
    1) ultralytics package (stable in this project layout)
    2) torch.hub yolov5 fallback
    """

    def __init__(self, model_name: str = 'yolov5s', device: str = 'cuda', confidence: float = 0.5):
        self.logger = logging.getLogger('ObjectDetector')
        self.device = device if torch.cuda.is_available() and device == 'cuda' else 'cpu'
        self.confidence = confidence
        self.backend = None

        if YOLO is not None:
            try:
                model_path = self._resolve_ultralytics_model(model_name)
                self.model = YOLO(model_path)
                self.backend = 'ultralytics'
                self.logger.info(f"Ultralytics model '{model_path}' loaded successfully")
            except Exception as e:
                self.logger.warning(f"Ultralytics backend init failed, trying torch.hub fallback: {e}")
                self.model = None
        else:
            self.model = None

        if self.model is None:
            try:
                # Fallback path kept for compatibility.
                self.model = torch.hub.load('ultralytics/yolov5', model_name, trust_repo=True)
                self.model = self.model.to(self.device)
                self.model.conf = confidence
                self.backend = 'torch_hub'
                self.logger.info(f"YOLOv5 model '{model_name}' loaded via torch.hub")
            except Exception as e:
                self.logger.error(f"Failed to initialize detector backend: {e}")
                raise


        # Canonical target -> model class aliases
        self.class_aliases = {
            'phone': {'phone', 'cell phone', 'mobile phone'},
            'earbuds': {'phone', 'cell phone', 'mobile phone', 'headphones', 'earbuds'},
            'powerbank': {'phone', 'cell phone', 'mobile phone', 'remote', 'book'},
            'bottle': {'bottle'},
            'cup': {'cup'},
            'keyboard': {'keyboard'},
            'mouse': {'mouse'},
            'book': {'book'},
            'apple': {'apple'},
            'scissors': {'scissors'},
            'fork': {'fork'},
            'spoon': {'spoon'},
        }

    def _resolve_ultralytics_model(self, model_name: str) -> str:
        """Map legacy yolov5 names to downloadable ultralytics weights."""
        name = (model_name or '').lower()
        mapping = {
            'yolov5n': 'yolov8n.pt',
            'yolov5s': 'yolov8s.pt',
            'yolov5m': 'yolov8m.pt',
            'yolov5l': 'yolov8l.pt',
            'yolov5x': 'yolov8x.pt',
        }
        if name.endswith('.pt'):
            return model_name
        return mapping.get(name, 'yolov8s.pt')

    def _is_target_match(self, class_name: str, target_class: Optional[str]) -> bool:
        """Check whether detected class matches target, with alias support."""
        if not target_class:
            return True
        c = class_name.lower().strip()
        t = target_class.lower().strip()
        aliases = self.class_aliases.get(t, {t})
        return c in aliases

    def _effective_confidence(self, target_class: Optional[str]) -> float:
        """Use lower confidence for small/hard classes such as phones."""
        if not target_class:
            return self.confidence
        t = target_class.lower().strip()
        if t in {'phone', 'earbuds', 'powerbank'}:
            return min(self.confidence, 0.22)
        return self.confidence

    def detect(self, frame: np.ndarray, target_class: Optional[str] = None) -> Dict:
        """Detect objects in frame."""
        detections = {
            'boxes': [],
            'confidences': [],
            'classes': [],
            'class_names': [],
            'frame_shape': frame.shape,
            'has_target': False,
        }

        effective_conf = self._effective_confidence(target_class)

        if self.backend == 'ultralytics':
            results = self.model.predict(
                source=frame,
                conf=effective_conf,
                device=self.device,
                verbose=False,
            )
            result = results[0]
            names = result.names
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                for i, box in enumerate(xyxy):
                    class_id = int(class_ids[i])
                    class_name = names[class_id]
                    if target_class and not self._is_target_match(class_name, target_class):
                        continue
                    detections['boxes'].append(box)
                    detections['confidences'].append(float(confs[i]))
                    detections['classes'].append(class_id)
                    detections['class_names'].append(class_name)
                    if target_class and self._is_target_match(class_name, target_class):
                        detections['has_target'] = True
        else:
            # torch.hub yolov5 fallback
            self.model.conf = effective_conf
            results = self.model(frame, verbose=False)
            for *box, conf, class_id in results.xyxy[0].cpu().numpy():
                class_name = self.model.names[int(class_id)]
                if target_class and not self._is_target_match(class_name, target_class):
                    continue
                detections['boxes'].append(box)
                detections['confidences'].append(float(conf))
                detections['classes'].append(int(class_id))
                detections['class_names'].append(class_name)
                if target_class and self._is_target_match(class_name, target_class):
                    detections['has_target'] = True

        detections['boxes'] = np.array(detections['boxes']) if detections['boxes'] else np.array([])
        detections['confidences'] = np.array(detections['confidences'])
        return detections

    def get_bbox_center(self, bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    def get_bbox_area(self, bbox: Tuple[float, float, float, float]) -> float:
        x1, y1, x2, y2 = bbox
        return (x2 - x1) * (y2 - y1)

    def draw_detections(self, frame: np.ndarray, detections: Dict, target_class: Optional[str] = None) -> np.ndarray:
        frame_viz = frame.copy()
        for i, bbox in enumerate(detections['boxes']):
            x1, y1, x2, y2 = bbox.astype(int)
            conf = detections['confidences'][i]
            class_name = detections['class_names'][i]
            color = (0, 255, 0) if (target_class and self._is_target_match(class_name, target_class)) else (255, 0, 0)
            cv2.rectangle(frame_viz, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame_viz, f"{class_name} {conf:.2f}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame_viz

    def filter_detections(self, detections: Dict, min_area: float = 100) -> Dict:
        filtered = {
            'boxes': [],
            'confidences': [],
            'classes': [],
            'class_names': [],
            'frame_shape': detections['frame_shape'],
            'has_target': False,
        }
        for i, bbox in enumerate(detections['boxes']):
            if self.get_bbox_area(bbox) >= min_area:
                filtered['boxes'].append(bbox)
                filtered['confidences'].append(detections['confidences'][i])
                filtered['classes'].append(detections['classes'][i])
                filtered['class_names'].append(detections['class_names'][i])
        filtered['boxes'] = np.array(filtered['boxes']) if filtered['boxes'] else np.array([])
        filtered['confidences'] = np.array(filtered['confidences'])
        filtered['has_target'] = detections['has_target']
        return filtered

    def get_target_detection(self, detections: Dict, target_class: str) -> Optional[Tuple]:
        best_idx = None
        best_conf = -1.0
        for i, class_name in enumerate(detections['class_names']):
            if not self._is_target_match(class_name, target_class):
                continue
            conf = float(detections['confidences'][i])
            if conf > best_conf:
                best_conf = conf
                best_idx = i
        if best_idx is None:
            return None
        return detections['boxes'][best_idx], detections['confidences'][best_idx]
