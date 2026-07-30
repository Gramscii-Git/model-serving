"""Local ASR server — Qwen3-ASR-1.7B on MLX (Apple Silicon), OpenAI-compatible.

Exposes the EXACT contract consumed by
src/services/transcription/transcription-service.ts (transcribeBuffer):

  POST /v1/audio/transcriptions   (multipart/form-data)
    file            : audio bytes (WAV 16k mono PCM16; the caller converts first)
    model           : kept for API compat (ignored — this server serves one model)
    language        : full name ("English"/"Italian"/"Korean") OR code ("en"); optional
    response_format : "json" | "verbose_json"  (verbose_json → word-level cues when
                      the forced aligner emits them, else segment-level)

  response (application/json):
    { "text": str, "language": str, "duration": float,
      "segments": [{"start": float, "end": float, "text": str}],
      "words":    [{"word": str, "start": float, "end": float}]   # only when available
    }

100% LOCAL on Apple Silicon via mlx-audio — no torch, no CUDA, no network at
inference time. Model id from ASR_MODEL (default mlx-community/Qwen3-ASR-1.7B-8bit).
A load failure surfaces loudly at startup rather than degrading silently.
"""
import logging
import os
import tempfile
import time
from typing import Optional

import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from mlx_audio.stt.utils import load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("asr")

ASR_MODEL = os.getenv("ASR_MODEL", "mlx-community/Qwen3-ASR-1.7B-8bit")
# Audio is split into chunks of this length for transcription; each chunk becomes
# one timestamped segment, so ~30s gives clip-friendly segment granularity.
CHUNK_DURATION = float(os.getenv("ASR_CHUNK_DURATION", "30.0"))

# Qwen3-ASR full language names → the short codes the MLX port expects. Unknown
# values (already codes, or unsupported) pass through; the model auto-detects on None.
_LANG_TO_CODE = {
    "chinese": "zh", "english": "en", "cantonese": "yue", "arabic": "ar",
    "german": "de", "french": "fr", "spanish": "es", "portuguese": "pt",
    "indonesian": "id", "italian": "it", "korean": "ko", "russian": "ru",
    "thai": "th", "vietnamese": "vi", "japanese": "ja", "turkish": "tr",
    "hindi": "hi", "malay": "ms", "dutch": "nl",
}


def _norm_lang(language: Optional[str]) -> Optional[str]:
    if not language:
        return None
    key = language.strip().lower()
    return _LANG_TO_CODE.get(key, key)


app = FastAPI(title="Local ASR (Qwen3-ASR-MLX)", version="1.0")
_model = None


def _get_model():
    global _model
    if _model is None:
        logger.info("Loading ASR model: %s", ASR_MODEL)
        _model = load_model(ASR_MODEL)
        logger.info("ASR model loaded")
    return _model


@app.on_event("startup")
def _warm():
    # Load at startup so the first request isn't slow and /health is honest.
    _get_model()


@app.get("/health")
def health():
    return {"status": "ok", "model": ASR_MODEL, "loaded": _model is not None}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default=""),
    language: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
):
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(raw)
        path = tf.name
    try:
        try:
            info = sf.info(path)
            duration = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0
        except Exception:
            duration = 0.0

        lang = _norm_lang(language)
        t0 = time.time()
        out = _get_model().generate(
            path, language=lang, chunk_duration=CHUNK_DURATION, verbose=False
        )
        logger.info(
            "transcribed %.1fs audio in %.2fs (lang=%s, fmt=%s)",
            duration, time.time() - t0, getattr(out, "language", lang), response_format,
        )

        text = getattr(out, "text", "") or ""
        # The model may return the detected language as a list (e.g. ["en"]) —
        # the caller expects a plain string, so unwrap it.
        out_lang = getattr(out, "language", None)
        if isinstance(out_lang, (list, tuple)):
            out_lang = out_lang[0] if out_lang else None
        out_lang = out_lang or lang or ""

        # The base ASR emits segment-level cues (dicts: start/end/text, optional words[]).
        # Sentence/aligner outputs expose .sentences (objects) instead — handle both.
        raw_segments = getattr(out, "segments", None)
        if not raw_segments and getattr(out, "sentences", None):
            raw_segments = [
                {"start": s.start, "end": s.end, "text": s.text} for s in out.sentences
            ]

        segments = []
        words = []
        for s in raw_segments or []:
            segments.append({
                "start": float(s.get("start", 0.0)),
                "end": float(s.get("end", 0.0)),
                "text": s.get("text", ""),
            })
            for w in (s.get("words") or []):
                words.append({
                    "word": w.get("word", w.get("text", "")),
                    "start": float(w.get("start", 0.0)),
                    "end": float(w.get("end", 0.0)),
                })

        resp = {"text": text, "language": out_lang, "duration": duration, "segments": segments}
        # verbose_json asks for word-level timestamps; include them when the model
        # produced them (else the caller falls back to segment-level cleanly).
        if response_format == "verbose_json" and words:
            resp["words"] = words
        return JSONResponse(resp)
    except Exception as e:
        logger.exception("transcription failed")
        return JSONResponse(status_code=500, content={"error": str(e)})
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass
