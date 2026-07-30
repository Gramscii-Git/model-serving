"""Docling HybridChunker service — the DOCLING_SERVICE_URL slot the app calls.

Receives extracted markdown and returns structure-aware chunks via Docling's
HybridChunker, token-aware on the OFFICIAL Qwen tokenizer. The markdown is
re-parsed into a DoclingDocument so the chunker can respect structure (it keeps
tables/sections intact and never splits mid-table). Each chunk is
``contextualize``d — its section headings are prepended — which markedly
improves retrieval over flat sentence-window splitting.

API unchanged: POST /chunk {text, ...} -> {chunks: [{text, index}]}.
"""
import os
import tempfile
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer

MODEL = os.getenv("TOKENIZER_MODEL", "mlx-community/Qwen3.6-35B-A3B-4bit")
MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "2000"))

_tokenizer = HuggingFaceTokenizer(
    tokenizer=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True),
    max_tokens=MAX_TOKENS,
)
_chunker = HybridChunker(tokenizer=_tokenizer)
_converter = DocumentConverter()

app = FastAPI(title="Docling Chunker", version="1.0")


class ChunkRequest(BaseModel):
    text: str
    document_id: Optional[str] = None
    semantic: Optional[bool] = True
    generate_summaries: Optional[bool] = False


@app.get("/health")
def health():
    return {"status": "ok", "tokenizer": MODEL, "max_tokens": MAX_TOKENS, "engine": "docling-hybridchunker"}


@app.post("/chunk")
def chunk(req: ChunkRequest):
    if not req.text or not req.text.strip():
        return {"chunks": []}

    # Re-parse the markdown into a DoclingDocument so HybridChunker can use the
    # structure (headings/tables) rather than splitting flat text blindly.
    fd, path = tempfile.mkstemp(suffix=".md")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(req.text)
        doc = _converter.convert(path).document
    finally:
        os.unlink(path)

    chunks = list(_chunker.chunk(doc))
    return {
        "chunks": [
            {"text": _chunker.contextualize(c), "index": i}
            for i, c in enumerate(chunks)
        ]
    }
