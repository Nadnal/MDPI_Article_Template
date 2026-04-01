"""Audio guidance system using text-to-speech."""

from __future__ import annotations

try:
    import pyttsx3
except Exception:  # pragma: no cover - runtime fallback when package is absent
    pyttsx3 = None

import queue
import threading
import time
import logging


class AudioGuide:
    """Text-to-speech based audio guidance system."""

    def __init__(self, engine: str = 'pyttsx3', language: str = 'en', speed: float = 1.0, volume: float = 0.9):
        """Initialize audio guidance system.

        Args:
            engine: TTS engine ('pyttsx3' or 'google')
            language: Language code ('en', 'zh', etc.)
            speed: Speech rate (0.5 to 2.0)
            volume: Volume level (0.0 to 1.0)
        """
        self.logger = logging.getLogger('AudioGuide')
        self.engine_type = engine
        self.language = language
        self.speed = speed
        self.volume = volume

        if engine == 'pyttsx3' and pyttsx3 is not None:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150 * speed)
            self.engine.setProperty('volume', volume)
            self.logger.info("pyttsx3 TTS engine initialized")
        else:
            self.logger.warning("TTS engine unavailable, falling back to console output")
            self.engine = None

        # Queue for managing speech requests
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.should_stop = False
        self._engine_lock = threading.Lock()

        # Start speech thread
        self.speech_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.speech_thread.start()

    def speak(self, text: str, wait: bool = False):
        """Speak text using TTS.

        Args:
            text: Text to speak
            wait: Whether to wait for speech to complete
        """
        self.speech_queue.put(text)
        self.logger.debug(f"Queued speech: {text}")

        if wait:
            while self.is_speaking:
                time.sleep(0.05)

    def _speech_worker(self):
        """Worker thread for managing speech output."""
        while not self.should_stop:
            try:
                text = self.speech_queue.get(timeout=0.5)
                if text:
                    self.is_speaking = True
                    self._speak_blocking(text)
                    self.is_speaking = False
            except queue.Empty:
                continue
            except Exception as e:
                self.is_speaking = False
                self.logger.error(f"Error in speech worker: {e}")

    def _speak_blocking(self, text: str):
        """Speak text and block until complete.

        Args:
            text: Text to speak
        """
        try:
            if self.should_stop:
                return

            if self.engine is None:
                print(f"[AudioGuide] {text}")
                return

            # pyttsx3 is not re-entrant; serialize all runAndWait calls.
            with self._engine_lock:
                self.engine.say(text)
                self.engine.runAndWait()
        except Exception as e:
            self.logger.error(f"Error speaking text: {e}")

    def stop(self):
        """Stop audio guidance system."""
        self.should_stop = True
        self.clear_queue()
        try:
            if self.engine is not None:
                # Avoid deadlock when stop() races with runAndWait() in worker thread.
                if self._engine_lock.acquire(timeout=0.2):
                    try:
                        self.engine.stop()
                    finally:
                        self._engine_lock.release()
                else:
                    self.logger.warning("Audio engine busy during stop; skipping immediate engine.stop()")
        except Exception:
            pass

        # Ensure worker thread exits before next session starts.
        if self.speech_thread.is_alive():
            self.speech_thread.join(timeout=1.0)

        self.logger.info("Audio guide stopped")

    # Guidance methods for specific instructions

    def guide_movement(self, direction: str):
        """Guide hand movement.

        Args:
            direction: Direction string (e.g., 'left', 'right', 'up', 'down')
        """
        zh_map = {
            'left': "请向左移动",
            'right': "请向右移动",
            'up': "请向上移动",
            'down': "请向下移动",
            'aligned': "手部已对齐目标",
        }
        en_map = {
            'left': "Move left",
            'right': "Move right",
            'up': "Move up",
            'down': "Move down",
            'aligned': "Hand is aligned",
        }
        msg = (zh_map if self.language.startswith('zh') else en_map).get(direction)
        if msg:
            self.speak(msg)

    def guide_distance(self, distance: float, threshold_near: float = 0.15):
        """Guide distance adjustment.

        Args:
            distance: Current normalized distance to object
            threshold_near: Distance threshold for "near"
        """
        if self.language.startswith('zh'):
            if distance < threshold_near:
                self.speak("目标已在可抓取范围")
            elif distance < 0.25:
                self.speak("请再靠近一点")
            elif distance < 0.5:
                self.speak("请向前移动")
            else:
                self.speak("目标较远，请向前")
            return

        if distance < threshold_near:
            self.speak("Object is within reach")
        elif distance < 0.25:
            self.speak("Move closer")
        elif distance < 0.5:
            self.speak("Move forward")
        else:
            self.speak("Object is too far")

    def guide_hand_control(self, instruction: str):
        """Guide hand control instructions.

        Args:
            instruction: Control instruction ('open', 'close', 'lower', 'raise')
        """
        if instruction == 'open':
            self.speak("Open your hand")
        elif instruction == 'close':
            self.speak("Close your hand")
        elif instruction == 'lower':
            self.speak("Lower your hand")
        elif instruction == 'raise':
            self.speak("Raise your hand")
        elif instruction == 'spread':
            self.speak("Spread your fingers")

    def guide_object_detected(self, object_name: str):
        """Announce object detection.

        Args:
            object_name: Name of detected object
        """
        if self.language.startswith('zh'):
            self.speak(f"已检测到{object_name}")
        else:
            self.speak(f"{object_name.capitalize()} detected")

    def guide_grasp_ready(self):
        """Announce grasp readiness."""
        self.speak("目标已在可抓取位置" if self.language.startswith('zh') else "Object is ready to grasp")

    def guide_success(self):
        """Announce successful grasp."""
        self.speak("抓取成功" if self.language.startswith('zh') else "Grasp successful")

    def guide_failure(self, reason: str = ""):
        """Announce grasp failure.

        Args:
            reason: Reason for failure
        """
        if self.language.startswith('zh'):
            self.speak(f"抓取失败。{reason}" if reason else "抓取失败")
            return

        if reason:
            self.speak(f"Grasp failed. {reason}")
        else:
            self.speak("Grasp failed")

    def confirm_target(self, object_name: str):
        """Confirm target object.

        Args:
            object_name: Name of target object
        """
        if self.language.startswith('zh'):
            self.speak(f"好的，正在为您寻找{object_name}")
        else:
            self.speak(f"Looking for {object_name}")

    def clear_queue(self):
        """Clear speech queue."""
        while not self.speech_queue.empty():
            try:
                self.speech_queue.get_nowait()
            except queue.Empty:
                break

    def wait_for_ready(self, timeout: float = 5.0) -> bool:
        """Wait until audio system is ready.

        Args:
            timeout: Maximum wait time in seconds

        Returns:
            True if ready, False if timeout
        """
        import time
        start = time.time()
        while self.is_speaking and (time.time() - start) < timeout:
            time.sleep(0.1)
        return not self.is_speaking


class GuidancePolicy:
    """Guidance policy manager - decides what guidance to give based on state."""

    def __init__(self, audio_guide: AudioGuide):
        """Initialize guidance policy.

        Args:
            audio_guide: AudioGuide instance
        """
        self.logger = logging.getLogger('GuidancePolicy')
        self.audio = audio_guide
        self.last_guidance = ""
        self.guidance_count = 0

    def generate_guidance(self, analysis, hand_state, object_info) -> str:
        """Generate guidance based on current state.

        Args:
            analysis: Spatial analysis results
            hand_state: Hand state information
            object_info: Object information

        Returns:
            Guidance string
        """
        guidance_items = []

        # Check if object is detected
        if not object_info.get('detected', False):
            guidance = "未找到目标，请调整位置" if self.audio.language.startswith('zh') else "Object not found. Adjusting position"
            self.audio.speak(guidance)
            return guidance

        # Check grasp readiness
        readiness = analysis.get('grasp_ready', {})

        if readiness.get('overall_ready', False):
            guidance = "可以抓取" if self.audio.language.startswith('zh') else "Ready to grasp"
            if self.last_guidance != guidance:
                self.audio.speak("目标已在手边，请张开手并抓取" if self.audio.language.startswith('zh') else "Object is in reach. Open your hand and grasp")
            self.last_guidance = guidance
            return guidance

        location_feedback = object_info.get('location_feedback')
        if location_feedback:
            guidance_items.append(location_feedback)

        # Distance guidance
        if not analysis.get('is_near', False):
            distance = analysis.get('distance_2d', 1.0)
            if distance > 0.5:
                guidance = "请靠近目标" if self.audio.language.startswith('zh') else "Move closer"
            else:
                guidance = "请向前移动" if self.audio.language.startswith('zh') else "Move forward"
            guidance_items.append(guidance)

        # Direction guidance
        direction = analysis.get('direction', 'aligned')
        if direction != 'aligned':
            if self.audio.language.startswith('zh'):
                if 'left' in direction:
                    guidance_items.append("向左")
                if 'right' in direction:
                    guidance_items.append("向右")
                if 'up' in direction:
                    guidance_items.append("向上")
                if 'down' in direction:
                    guidance_items.append("向下")
            else:
                if 'left' in direction:
                    guidance_items.append("move left")
                if 'right' in direction:
                    guidance_items.append("move right")
                if 'up' in direction:
                    guidance_items.append("move up")
                if 'down' in direction:
                    guidance_items.append("move down")

        # Hand control guidance
        if hand_state.get('is_closed', False):
            guidance_items.append("请张开手" if self.audio.language.startswith('zh') else "Open your hand")

        # Generate final guidance
        if guidance_items:
            guidance = "，".join(guidance_items) if self.audio.language.startswith('zh') else " and ".join(guidance_items)
        else:
            guidance = "请调整位置" if self.audio.language.startswith('zh') else "Adjust position"

        # Avoid repeating same guidance too often
        self.guidance_count += 1
        if self.last_guidance != guidance and self.guidance_count > 10:
            self.audio.speak(guidance)
            self.last_guidance = guidance
            self.guidance_count = 0

        return guidance

    def reset(self):
        """Reset guidance policy state."""
        self.last_guidance = ""
        self.guidance_count = 0


