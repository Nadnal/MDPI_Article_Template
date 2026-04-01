"""Asynchronous GitHub Models vision fallback for hard-to-detect targets."""

from __future__ import annotations

import base64
import importlib
import json
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

OpenAI = None
try:  # pragma: no cover - optional runtime dependency
    _openai_mod = importlib.import_module("openai")
    OpenAI = getattr(_openai_mod, "OpenAI", None)
except Exception:
    OpenAI = None


class GithubVisionFallback:
    """Run cloud vision checks in background while local detector keeps running."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None, logger: Optional[logging.Logger] = None):
        self.cfg = cfg or {}
        self.logger = logger or logging.getLogger("GithubVisionFallback")

        self.enabled = bool(self.cfg.get("enabled", False))
        self.token = (os.getenv("GITHUB_TOKEN") or "").strip()
        self.model = str(self.cfg.get("model", "gpt-4o-mini"))
        self.base_url = str(self.cfg.get("base_url", "https://models.inference.ai.azure.com"))
        self.timeout_sec = float(self.cfg.get("timeout_sec", 8.0))
        self.request_interval_sec = float(self.cfg.get("request_interval_sec", 1.0))
        self.max_result_age_sec = float(self.cfg.get("max_result_age_sec", 2.0))
        self.min_confidence = float(self.cfg.get("min_confidence", 0.45))
        self.jpeg_quality = int(self.cfg.get("image_jpeg_quality", 75))

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gh-vision")
        self._future: Optional[Future] = None
        self._last_submit_ts = 0.0
        self._last_result: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

        if not self.enabled:
            self.logger.info("GitHub vision fallback disabled by config")
        elif not self.token:
            self.enabled = False
            self.logger.warning("GitHub vision fallback disabled: missing GITHUB_TOKEN")
        elif OpenAI is None:
            self.enabled = False
            self.logger.warning("GitHub vision fallback disabled: openai SDK not available")

    def _encode_frame(self, frame: np.ndarray) -> Optional[str]:
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), max(30, min(95, self.jpeg_quality))],
        )
        if not ok:
            return None
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _build_prompt(self, target: str) -> str:
        return (
            "You are a vision detector helper. "
            f"Determine whether the image contains target object '{target}'. "
            "Return strict JSON only with keys: "
            "found (bool), confidence (0..1), bbox_norm ([x1,y1,x2,y2] normalized 0..1 or null), "
            "label (string), reason (short string)."
        )

    def _call_model(self, frame: np.ndarray, target: str) -> Dict[str, Any]:
        b64 = self._encode_frame(frame)
        if not b64:
            return {"ok": False, "error": "frame_encode_failed"}

        client = OpenAI(api_key=self.token, base_url=self.base_url, timeout=self.timeout_sec)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": self._build_prompt(target)},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Target: {target}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        )

        content = (resp.choices[0].message.content or "{}").strip()
        try:
            data = json.loads(content)
        except Exception:
            return {"ok": False, "error": "invalid_json", "raw": content}

        found = bool(data.get("found", False))
        confidence = float(data.get("confidence", 0.0) or 0.0)
        bbox_norm = data.get("bbox_norm")
        if bbox_norm is not None:
            if not isinstance(bbox_norm, list) or len(bbox_norm) != 4:
                bbox_norm = None
            else:
                try:
                    bbox_norm = [float(v) for v in bbox_norm]
                except Exception:
                    bbox_norm = None

        return {
            "ok": True,
            "found": found,
            "confidence": confidence,
            "bbox_norm": bbox_norm,
            "label": str(data.get("label", "")),
            "reason": str(data.get("reason", "")),
            "ts": time.time(),
            "target": target,
            "source": "github_models_vision",
        }

    def submit(self, frame: np.ndarray, target: str) -> bool:
        """Schedule one async cloud vision request if interval and worker allow."""
        if not self.enabled:
            return False

        now = time.time()
        if (now - self._last_submit_ts) < self.request_interval_sec:
            return False

        if self._future is not None and not self._future.done():
            return False

        frame_copy = frame.copy()
        target_copy = str(target)
        self._future = self._executor.submit(self._call_model, frame_copy, target_copy)
        self._last_submit_ts = now
        return True

    def _poll_future(self):
        if self._future is None or not self._future.done():
            return
        try:
            result = self._future.result()
            with self._lock:
                self._last_result = result
        except Exception as exc:  # pragma: no cover - runtime safety
            self.logger.warning(f"GitHub vision fallback request failed: {exc}")
        finally:
            self._future = None

    def get_latest_hit(self, target: str) -> Optional[Dict[str, Any]]:
        """Get recent positive result for target with confidence and freshness checks."""
        self._poll_future()
        with self._lock:
            res = dict(self._last_result) if self._last_result else None

        if not res:
            return None
        if str(res.get("target", "")).lower() != str(target).lower():
            return None
        if not res.get("ok") or not res.get("found"):
            return None
        if float(res.get("confidence", 0.0)) < self.min_confidence:
            return None
        if (time.time() - float(res.get("ts", 0.0))) > self.max_result_age_sec:
            return None
        return res

    @staticmethod
    def denormalize_bbox(bbox_norm: Optional[list], frame_shape: Tuple[int, int, int]) -> Optional[np.ndarray]:
        if not bbox_norm:
            return None
        h, w = int(frame_shape[0]), int(frame_shape[1])
        x1 = int(max(0, min(w - 1, round(float(bbox_norm[0]) * w))))
        y1 = int(max(0, min(h - 1, round(float(bbox_norm[1]) * h))))
        x2 = int(max(0, min(w - 1, round(float(bbox_norm[2]) * w))))
        y2 = int(max(0, min(h - 1, round(float(bbox_norm[3]) * h))))
        if x2 <= x1 or y2 <= y1:
            return None
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def shutdown(self):
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass


