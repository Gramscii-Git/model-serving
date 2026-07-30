"""Minimal OpenAI-compatible embeddings server (BGE-M3) for the local companion.

Native: FastAPI + sentence-transformers. No fragile acceleration extras.
The model id is read from EMBED_MODEL (no hardcoding); a load failure surfaces
loudly at startup rather than degrading silently.

Supports `encoding_format: "base64"` — the OpenAI SDKs request base64 by default,
encoding the vector as raw float32 bytes. Returning a plain float list while the
client expects base64 makes the client reinterpret the floats as bytes (1024 →
256), so this MUST be handled.

Multimodal: when the model is a Qwen3-VL-Embedding (multimodal) checkpoint, the
endpoint ALSO accepts the chat-style `messages` format (the shape the rag-service
VLEmbedding client sends for image queries). Image content arrives as a
`data:<mime>;base64,<b64>` URL inside `messages[*].content[*].image_url.url`; we
decode it to a PIL image and call `model.encode([{"image": img, "text": ...}])`,
the multimodal input form documented on the Qwen3-VL-Embedding model card. The
existing text `input` path is unchanged.
"""
import base64
import binascii
import io
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("embeddings")

# MPS cache flush cadence. empty_cache() forces a full MPS sync (drains pending GPU
# work), so calling it after EVERY encode serializes the request path. Flush every
# Nth call instead: the caching allocator reuses buffers between flushes, so the
# footprint still plateaus at the real working set without syncing on the hot path.
_MPS_AVAILABLE = torch.backends.mps.is_available()
_MPS_EMPTY_CACHE_EVERY = int(os.getenv("MPS_EMPTY_CACHE_EVERY", "32"))
_encode_count = 0

MODEL_ID = os.getenv("EMBED_MODEL", "google/embeddinggemma-300m")
# Output dimension. Qwen3-VL-Embedding (MRL) supports truncating 2048->1024 so the
# vectors fit the existing pgvector(1024) columns; unset = the model's native dim.
_EMBED_DIM = os.getenv("EMBED_DIM")

app = FastAPI(title="Local Embeddings", version="1.1")
model = SentenceTransformer(
    MODEL_ID,
    truncate_dim=int(_EMBED_DIM) if _EMBED_DIM else None,
    trust_remote_code=True,
)


def _warmup():
    """First encode after load compiles the Metal kernels (~50s on MPS). Pay it
    once in the background at startup so the first retrieval query isn't slow."""
    try:
        t0 = time.monotonic()
        _encode(["warmup"])
        logger.info("Embeddings warmup complete in %.1fs", time.monotonic() - t0)
    except Exception as e:  # best-effort; the model still serves
        logger.warning("Embeddings warmup failed: %r", e)


# Keep the model hot: after long idle the MPS context cools and the next encode
# recompiles. A tiny periodic encode keeps kernels warm. Disable with =0.
_KEEPALIVE_SEC = int(os.getenv("EMBED_KEEPALIVE_SEC", "120"))


def _keepalive_loop():
    while True:
        time.sleep(_KEEPALIVE_SEC)
        try:
            _encode(["ping"])
        except Exception as e:
            logger.warning("Embeddings keep-alive failed: %r", e)


@app.on_event("startup")
def _on_startup():
    threading.Thread(target=_warmup, daemon=True).start()
    if _KEEPALIVE_SEC > 0:
        threading.Thread(target=_keepalive_loop, daemon=True).start()


# sentence-transformers / MPS is not safe to call concurrently from multiple
# request threads (the encode mutates shared model state and the Metal context is
# single-stream). Serialize all encodes — text and image alike — behind one lock.
_encode_lock = threading.Lock()


class EmbeddingRequest(BaseModel):
    # `input` is the OpenAI text path. `messages` is the chat-style multimodal
    # path (what VLEmbedding sends for images). Exactly one is required.
    input: Optional[Union[str, List[str]]] = None
    messages: Optional[List[Dict[str, Any]]] = None
    model: Optional[str] = None
    encoding_format: Optional[str] = "float"  # "float" or "base64"
    # Native sentence-transformers prompt selector. EmbeddingGemma registers
    # "query" / "document" prompts in its config; passing the name applies the
    # correct prompt server-side (no manual prefixing). None = raw encode.
    prompt_name: Optional[str] = None


def _encode(inputs: list, prompt_name: Optional[str] = None) -> np.ndarray:
    """Single choke-point for every model.encode call (text or multimodal).

    `inputs` is whatever sentence-transformers accepts: a list of strings for the
    text path, or a list of {"image": PIL.Image, "text": str?} dicts for the
    multimodal path. `prompt_name` selects a model-registered prompt natively
    (e.g. EmbeddingGemma "query"/"document"); None encodes raw. Serialized behind
    _encode_lock to keep the MPS context sane.
    """
    global _encode_count
    with _encode_lock:
        out = model.encode(inputs, prompt_name=prompt_name,
                           normalize_embeddings=True, convert_to_numpy=True)
        # Periodically return the MPS cached buffer pool to the OS so phys_footprint
        # stays at the real working set (~3.5GB) instead of ballooning (~35GB observed)
        # — the MPS caching allocator otherwise HOLDS freed buffers. Done every Nth call
        # (not every call) to avoid a full GPU sync on the hot path; `out` is already a
        # numpy/CPU array, so the flush can't disturb the result we're about to return.
        _encode_count += 1
        if _MPS_AVAILABLE and _encode_count % _MPS_EMPTY_CACHE_EVERY == 0:
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        return out


def _encode_one_for_format(vec, encoding_format: Optional[str]):
    """Render a single vector to the OpenAI wire shape (float list or base64)."""
    if encoding_format == "base64":
        # raw float32 little-endian bytes → base64, matching the OpenAI wire format
        return base64.b64encode(vec.astype("<f4").tobytes()).decode("utf-8")
    return vec.astype(np.float32).tolist()


def _parse_messages_to_encode_input(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract a single sentence-transformers multimodal input dict from the
    chat-style `messages` payload VLEmbedding sends.

    Pulls the first image_url (a data: URL with base64 bytes) and any text part
    out of messages[*].content[*]; returns {"image": PIL.Image, "text"?: str}.
    Raises HTTP 400 on a malformed / missing image rather than failing silently.
    """
    image: Optional[Image.Image] = None
    text_parts: List[str] = []

    for msg in messages:
        content = msg.get("content")
        # content may be a plain string or a list of typed parts
        if isinstance(content, str):
            if content:
                text_parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "image_url" and image is None:
                url = (part.get("image_url") or {}).get("url", "")
                image = _decode_data_url_image(url)
            elif ptype == "text":
                txt = part.get("text") or ""
                if txt:
                    text_parts.append(txt)

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="messages payload contained no image_url with a data: URL",
        )

    encode_input: Dict[str, Any] = {"image": image}
    if text_parts:
        encode_input["text"] = "\n".join(text_parts)
    return encode_input


def _decode_data_url_image(url: str) -> Image.Image:
    """Decode a `data:<mime>;base64,<b64>` URL into an RGB PIL image."""
    if not url or "base64," not in url:
        raise HTTPException(
            status_code=400,
            detail="image_url.url must be a data: URL with base64-encoded bytes",
        )
    b64 = url.split("base64,", 1)[1]
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid base64 image: {e}")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:  # PIL raises a grab-bag of errors on bad bytes
        raise HTTPException(status_code=400, detail=f"cannot decode image: {e}")


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.post("/v1/embeddings")
def create_embeddings(req: EmbeddingRequest):
    # ---- Multimodal path: chat-style `messages` with an image (VLEmbedding) ----
    if req.messages is not None:
        encode_input = _parse_messages_to_encode_input(req.messages)
        vectors = _encode([encode_input])
        embedding = _encode_one_for_format(vectors[0], req.encoding_format)
        return {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": embedding}],
            "model": MODEL_ID,
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    # ---- Text path (unchanged behaviour) ----
    if req.input is None:
        raise HTTPException(
            status_code=400, detail="request must include either 'input' or 'messages'"
        )
    texts = [req.input] if isinstance(req.input, str) else req.input
    vectors = _encode(texts, prompt_name=req.prompt_name)

    data = []
    for i, vec in enumerate(vectors):
        embedding = _encode_one_for_format(vec, req.encoding_format)
        data.append({"object": "embedding", "index": i, "embedding": embedding})

    return {
        "object": "list",
        "data": data,
        "model": MODEL_ID,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }
