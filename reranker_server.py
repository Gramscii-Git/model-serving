"""Local reranker server (Qwen3-Reranker-0.6B, text-only) for the companion.

Exposes POST /v1/score with the exact contract consumed by
rag-service/llm/reranker.py (vLLM /v1/score shape):

  request : {"model": str, "text_1": <query>, "text_2": [<doc>, ...]}
  response: {"data": [{"index": i, "score": float}, ...], "model": str}

rag-service forces text-only documents, so ``text_2`` entries are plain
strings; the multimodal ``{"content": [{"type": "text", ...}]}`` form is still
tolerated by concatenating its text parts (images are ignored — this is a
text reranker). Scores are mapped to 0-1 via sigmoid because rag-service keeps
chunks above a 0.15 relevance threshold.

Native: FastAPI + sentence-transformers CrossEncoder, running on Apple Silicon
(MPS). The model id comes from RERANK_MODEL (no hardcoding); a load failure
surfaces loudly at startup rather than degrading silently.
"""
import logging
import os
import threading
import time
from typing import Any, List, Optional

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("reranker")

MODEL_ID = os.getenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B")
# Default reranking instruction per the model card; override via env per use case.
PROMPT = os.getenv("RERANK_PROMPT", "Retrieve text relevant to the user's query.")

app = FastAPI(title="Local Reranker", version="1.0")
# Run on Apple GPU (MPS) when available — verified no float64 crash for this
# model and ~2.7x faster than CPU. Override with RERANK_DEVICE if needed.
_DEVICE = os.getenv("RERANK_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")
model = CrossEncoder(MODEL_ID, trust_remote_code=True, device=_DEVICE)
_sigmoid = torch.nn.Sigmoid()

# Serialize all predict() calls: warmup, keep-alive and real requests share one
# MPS context; running them concurrently can race and offers no speedup here.
_predict_lock = threading.Lock()

# MPS cache flush cadence — see embedding_server.py. empty_cache() forces a full MPS
# sync, so flush every Nth predict (not every call) to keep it off the hot path while
# still plateauing the footprint at the real working set.
_MPS_EMPTY_CACHE_EVERY = int(os.getenv("MPS_EMPTY_CACHE_EVERY", "32"))
_predict_count = 0


def _run_score(pairs, prompt: str = None):
    """Single choke point for model.predict — used by /v1/score, warmup, keep-alive."""
    global _predict_count
    with _predict_lock:
        out = model.predict(
            pairs,
            prompt=prompt or PROMPT,
            activation_fn=_sigmoid,
            convert_to_numpy=True,
        )
        # Periodically return the MPS cached buffer pool to the OS so the idle footprint
        # stays at the real working set (the MPS allocator otherwise HOLDS freed buffers
        # → phys_footprint balloons, ~6.7GB observed for a 0.6B model). Every Nth predict,
        # not every call, to keep the full GPU sync off the hot path; `out` is already
        # numpy/CPU so the flush can't disturb it.
        _predict_count += 1
        if _DEVICE == "mps" and _predict_count % _MPS_EMPTY_CACHE_EVERY == 0:
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        return out


def _warmup():
    """The FIRST inference after load compiles the Metal kernels (~50s on MPS).
    Pay it once in the background at startup so the first real chat query — which
    has a 60s client timeout — doesn't eat the compile and fall back to score 0."""
    try:
        t0 = time.monotonic()
        _run_score([("warmup query", "warmup document for MPS kernel compilation")])
        logger.info("Reranker warmup complete in %.1fs (device=%s)", time.monotonic() - t0, _DEVICE)
    except Exception as e:  # warmup is best-effort; the model still serves
        logger.warning("Reranker warmup failed: %r", e)


# After a long idle the MPS context cools and the next inference recompiles
# (~50s). A tiny periodic score keeps the kernels hot. Disable with =0.
_KEEPALIVE_SEC = int(os.getenv("RERANK_KEEPALIVE_SEC", "120"))


def _keepalive_loop():
    while True:
        time.sleep(_KEEPALIVE_SEC)
        try:
            _run_score([("ping", "pong")])
        except Exception as e:
            logger.warning("Reranker keep-alive failed: %r", e)


@app.on_event("startup")
def _on_startup():
    # Threads, not blocking the import: /health answers immediately while the
    # model warms; the first real query lands after warmup in normal use.
    threading.Thread(target=_warmup, daemon=True).start()
    if _KEEPALIVE_SEC > 0:
        threading.Thread(target=_keepalive_loop, daemon=True).start()


class ScoreRequest(BaseModel):
    text_1: str
    text_2: List[Any]
    model: Optional[str] = None
    # Istruzione PER-RICHIESTA (2026-07-28). Il prompt era unico per server, quindi il
    # secondo parere dell'ammissione capitoli usava l'istruzione del retrieval
    # («Retrieve text relevant to the user's query»), semanticamente sbagliata per
    # «questo topic appartiene a questo capitolo?». Assente -> RERANK_PROMPT come
    # sempre: retrocompatibile per costruzione, nessun client esistente cambia.
    prompt: Optional[str] = None


def _doc_to_text(doc: Any) -> str:
    """``text_2`` entries are strings; tolerate the multimodal content form by
    joining its text parts (image parts are dropped — text-only reranking)."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        parts = doc.get("content")
        if isinstance(parts, list):
            return " ".join(
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and p.get("type") == "text"
            )
        return str(doc.get("text", ""))
    return str(doc)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}


@app.post("/v1/score")
def score(req: ScoreRequest):
    docs = [_doc_to_text(d) for d in req.text_2]
    if not docs:
        return {"data": [], "model": MODEL_ID}

    pairs = [(req.text_1, d) for d in docs]
    scores = _run_score(pairs, prompt=req.prompt)
    return {
        "data": [{"index": i, "score": float(s)} for i, s in enumerate(scores)],
        "model": MODEL_ID,
    }
