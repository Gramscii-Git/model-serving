"""Lightweight chunker service (drop-in for the Docling chunker).

Native, no Docling: receives already-extracted text and returns semantic chunks
using LlamaIndex's SentenceSplitter with the OFFICIAL Gemma tokenizer (token-aware
boundaries, ~2000 tokens). Matches the API the app expects: POST /chunk → {chunks}.
"""
import os
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from llama_index.core.node_parser import SentenceSplitter
from transformers import AutoTokenizer

MODEL = os.getenv("TOKENIZER_MODEL", "mlx-community/gemma-4-E4B-it-4bit")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

_tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
_splitter = SentenceSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    tokenizer=_tok.encode,  # official tokenizer → exact token-aware splitting
)

app = FastAPI(title="Local Chunker", version="1.0")


class ChunkRequest(BaseModel):
    text: str
    document_id: Optional[str] = None
    semantic: Optional[bool] = True
    generate_summaries: Optional[bool] = False


@app.get("/health")
def health():
    return {"status": "ok", "tokenizer": MODEL, "chunk_size": CHUNK_SIZE}


@app.post("/chunk")
def chunk(req: ChunkRequest):
    pieces = _splitter.split_text(req.text)
    return {"chunks": [{"text": p, "index": i} for i, p in enumerate(pieces)]}
