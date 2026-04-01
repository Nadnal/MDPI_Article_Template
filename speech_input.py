"""Speech input helper: microphone recording + speech transcription backends."""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import json
import os
import re
import tempfile
import time
import wave
from pathlib import Path
from typing import Optional
from urllib.parse import quote
import email.utils

_LOCAL_WHISPER_MODEL = None


_LAST_SPEECH_ERROR = ""


def _set_last_error(message: str):
    global _LAST_SPEECH_ERROR
    _LAST_SPEECH_ERROR = message or ""


def get_last_speech_error() -> str:
    return _LAST_SPEECH_ERROR


def _get_local_whisper_model(model_size: str = "small"):
    """Lazy-load local faster-whisper model for offline ASR."""
    global _LOCAL_WHISPER_MODEL
    if _LOCAL_WHISPER_MODEL is not None:
        return _LOCAL_WHISPER_MODEL

    try:
        from faster_whisper import WhisperModel
    except Exception:
        _set_last_error("本地ASR缺失: 请安装 faster-whisper")
        return None

    try:
        model_ref = model_size
        # Accept both model names (e.g. "small") and local model directories.
        if any(sep in model_size for sep in ("\\", "/")):
            p = Path(model_size)
            if not p.exists():
                _set_last_error(f"本地ASR模型路径不存在: {model_size}")
                return None
            model_ref = str(p)

        # CPU-friendly default to make local ASR usable on most laptops.
        _LOCAL_WHISPER_MODEL = WhisperModel(model_ref, device="cpu", compute_type="int8")
        return _LOCAL_WHISPER_MODEL
    except Exception as exc:
        _set_last_error(f"本地ASR模型加载失败: {exc}")
        return None


def record_wav(duration_sec: float = 4.0, samplerate: int = 16000) -> str:
    """Record microphone audio and return temp wav file path."""
    try:
        import sounddevice as sd
        from scipy.io.wavfile import write
    except Exception as exc:
        _set_last_error("录音依赖缺失：请安装 sounddevice/scipy")
        raise RuntimeError("语音录音依赖缺失，请安装 sounddevice 和 scipy") from exc

    frames = int(duration_sec * samplerate)
    audio = sd.rec(frames, samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    write(tmp.name, samplerate, audio)
    return tmp.name


def transcribe_with_openai(wav_path: str, language: str = "zh") -> Optional[str]:
    """Transcribe wav using OpenAI Whisper API. Returns text or None."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        _set_last_error("OpenAI Whisper 未配置 OPENAI_API_KEY")
        return None

    try:
        from openai import OpenAI
    except Exception:
        _set_last_error("openai SDK 未安装")
        return None

    try:
        client = OpenAI(api_key=api_key)
        with open(wav_path, "rb") as f:
            result = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language=language,
            )
        text = getattr(result, "text", None)
        if text and text.strip():
            _set_last_error("")
            return text.strip()
        _set_last_error("OpenAI Whisper 返回空文本")
        return None
    except Exception as exc:
        _set_last_error(f"OpenAI Whisper 调用失败: {exc}")
        return None


def transcribe_with_local_whisper(wav_path: str, language: str = "zh") -> Optional[str]:
    """Transcribe wav using local faster-whisper backend."""
    model_size = (os.getenv("LOCAL_WHISPER_MODEL") or "small").strip()
    model = _get_local_whisper_model(model_size=model_size)
    if model is None:
        return None

    try:
        # Pass 1: VAD on for noise robustness.
        segments, _ = model.transcribe(
            wav_path,
            language=language,
            vad_filter=True,
            beam_size=3,
            temperature=0.0,
            initial_prompt="请识别中文短句，例如：我想要矿泉水。",
        )
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            # Pass 2: if VAD trims too aggressively, retry without VAD.
            segments2, _ = model.transcribe(
                wav_path,
                language=language,
                vad_filter=False,
                beam_size=3,
                temperature=0.0,
            )
            text = "".join(seg.text for seg in segments2).strip()

        text = normalize_asr_text(text)
        if text:
            _set_last_error("")
            return text
        _set_last_error("本地ASR返回空文本")
        return None
    except Exception as exc:
        _set_last_error(f"本地ASR识别失败: {exc}")
        return None


def _has_xunfei_credentials() -> bool:
    return bool(os.getenv("XF_APP_ID") and os.getenv("XF_API_KEY") and os.getenv("XF_API_SECRET"))


def transcribe_with_xunfei(wav_path: str) -> Optional[str]:
    """Transcribe wav using iFlytek IAT websocket API. Returns text or None."""
    app_id = (os.getenv("XF_APP_ID") or "").strip()
    api_key = (os.getenv("XF_API_KEY") or "").strip()
    api_secret = (os.getenv("XF_API_SECRET") or "").strip()

    if not (app_id and api_key and api_secret):
        _set_last_error("讯飞未配置完整凭据：需要 XF_APP_ID/XF_API_KEY/XF_API_SECRET")
        return None

    try:
        import websocket
    except Exception:
        _set_last_error("讯飞依赖缺失：请安装 websocket-client")
        return None

    hosts = ["ws-api.xfyun.cn", "iat-api.xfyun.cn"]
    # RFC1123 date must be English for signature verification.
    date = email.utils.formatdate(usegmt=True)

    def _build_ws_url(host: str) -> str:
        path = "/v2/iat"
        base_url = f"wss://{host}{path}"
        signature_origin = f"host: {host}\ndate: {date}\nGET {path} HTTP/1.1"
        signature_sha = hmac.new(api_secret.encode("utf-8"), signature_origin.encode("utf-8"), hashlib.sha256).digest()
        signature = base64.b64encode(signature_sha).decode("utf-8")
        authorization_origin = (
            f'api_key="{api_key}", algorithm="hmac-sha256", '
            f'headers="host date request-line", signature="{signature}"'
        )
        authorization = base64.b64encode(authorization_origin.encode("utf-8")).decode("utf-8")
        return f"{base_url}?authorization={quote(authorization)}&date={quote(date)}&host={host}"

    try:
        with wave.open(wav_path, "rb") as wf:
            pcm_bytes = wf.readframes(wf.getnframes())
    except Exception as exc:
        _set_last_error(f"读取录音文件失败: {exc}")
        return None

    frame_size = 1280
    interval = 0.04
    host_errors = []
    for host in hosts:
        url = _build_ws_url(host)
        text_parts = []

        try:
            ws = websocket.create_connection(url, timeout=30)

            # first frame
            first_chunk = pcm_bytes[:frame_size]
            idx = len(first_chunk)
            ws.send(json.dumps({
                "common": {"app_id": app_id},
                "business": {
                    "language": "zh_cn",
                    "domain": "iat",
                    "accent": "mandarin",
                    "vad_eos": 2000,
                },
                "data": {
                    "status": 0,
                    "format": "audio/L16;rate=16000",
                    "audio": base64.b64encode(first_chunk).decode("utf-8"),
                    "encoding": "raw",
                },
            }))

            while True:
                try:
                    result_raw = ws.recv()
                except Exception as exc:
                    # Server may close socket after final frame; accept collected text.
                    if text_parts:
                        text = "".join(text_parts).strip()
                        if text:
                            _set_last_error("")
                            return text
                    host_errors.append(f"{host}: recv关闭({exc})")
                    result_raw = ""

                if result_raw:
                    result = json.loads(result_raw)
                    if result.get("code", -1) != 0:
                        ws.close()
                        host_errors.append(f"{host}: code={result.get('code')}, message={result.get('message')}")
                        break

                    data = result.get("data", {})
                    ws_items = (data.get("result") or {}).get("ws", [])
                    for item in ws_items:
                        for cw in item.get("cw", []):
                            text_parts.append(cw.get("w", ""))

                    if data.get("status") == 2:
                        ws.close()
                        text = "".join(text_parts).strip()
                        if text:
                            _set_last_error("")
                            return text
                        host_errors.append(f"{host}: 返回空文本")
                        break

                if idx >= len(pcm_bytes):
                    ws.send(json.dumps({
                        "data": {
                            "status": 2,
                            "format": "audio/L16;rate=16000",
                            "audio": "",
                            "encoding": "raw",
                        }
                    }))
                    time.sleep(interval)
                    continue

                next_chunk = pcm_bytes[idx: idx + frame_size]
                idx += frame_size
                ws.send(json.dumps({
                    "data": {
                        "status": 1,
                        "format": "audio/L16;rate=16000",
                        "audio": base64.b64encode(next_chunk).decode("utf-8"),
                        "encoding": "raw",
                    }
                }))
                time.sleep(interval)

            try:
                ws.close()
            except Exception:
                pass

        except Exception as exc:
            host_errors.append(f"{host}: 连接异常({exc})")
            continue

    _set_last_error("讯飞调用失败: " + " | ".join(host_errors) if host_errors else "讯飞调用异常: 未知错误")
    return None


def get_user_command_from_voice(duration_sec: float = 4.0, language: str = "zh") -> Optional[str]:
    """Record and transcribe a single voice command.

    Backend order:
    1) Local faster-whisper (offline)
    2) iFlytek (XF_APP_ID/XF_API_KEY/XF_API_SECRET)
    3) OpenAI Whisper (OPENAI_API_KEY)

    Important behavior:
    - If iFlytek credentials are present, do NOT override iFlytek errors with OpenAI errors.
    """
    try:
        wav_path = record_wav(duration_sec=duration_sec)
    except Exception:
        return None

    try:
        # Prefer local ASR first to avoid cloud dependency.
        text_local = transcribe_with_local_whisper(wav_path, language=language)
        if text_local:
            return text_local
        local_err = get_last_speech_error()

        use_xf = _has_xunfei_credentials()
        if use_xf:
            text_xf = transcribe_with_xunfei(wav_path)
            if text_xf:
                return text_xf
            xf_err = get_last_speech_error()
        else:
            xf_err = "讯飞未配置"

        text_openai = transcribe_with_openai(wav_path, language=language)
        if text_openai:
            return normalize_asr_text(text_openai)
        openai_err = get_last_speech_error()

        _set_last_error(f"本地ASR失败: {local_err} | 讯飞: {xf_err} | OpenAI: {openai_err}")
        return None
    finally:
        try:
            os.remove(wav_path)
        except Exception:
            pass


def normalize_asr_text(text: Optional[str]) -> str:
    """Normalize common ASR noise to improve downstream intent parsing."""
    if not text:
        return ""

    t = str(text).strip()
    t = re.sub(r"[\s\u3000]+", "", t)
    t = re.sub(r"[，。！？、,.!?;；:'\"“”‘’]", "", t)

    # Common ASR substitutions around "矿泉水" requests.
    replacements = {
        "矿泉谁": "矿泉水",
        "矿权水": "矿泉水",
        "矿前水": "矿泉水",
        "瓶装谁": "瓶装水",
        "我要拿矿泉水": "我想要矿泉水",
    }
    for src, dst in replacements.items():
        t = t.replace(src, dst)

    return t



