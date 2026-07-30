#!/usr/bin/env python3
"""Reindex a project's vector columns to EmbeddingGemma (768-dim) via the local
embedding server (:8204), using the NATIVE document prompt. Drops+re-adds each
vector column as vector(768) then re-embeds its source text column.

Usage: reindex_embeddinggemma.py <postgres_url> [--dry-run]
"""
import sys, json, requests, psycopg2

DB = sys.argv[1]
DRY = "--dry-run" in sys.argv
EMBED_URL = "http://127.0.0.1:8204/v1/embeddings"
BATCH = 32

# (table, source_text_col, vector_col) — only LIVE columns (description_embedding
# is dropped separately as part of the VL purge).
COLUMNS = [
    ("vector_embeddings", "content", "embedding"),
    ("document_topics", "summary_text", "summary_embedding"),
    ("data_vector_embeddings", "text", "embedding"),
]


def embed(texts):
    r = requests.post(EMBED_URL, json={"input": texts, "prompt_name": "document"}, timeout=180)
    r.raise_for_status()
    data = sorted(r.json()["data"], key=lambda x: x["index"])
    return [d["embedding"] for d in data]


def vec_literal(v):
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def main():
    conn = psycopg2.connect(DB); conn.autocommit = False
    cur = conn.cursor()
    for table, tcol, vcol in COLUMNS:
        cur.execute(f"SELECT to_regclass('public.{table}')")
        if cur.fetchone()[0] is None:
            print(f"  {table}: assente, skip"); continue
        cur.execute("SELECT 1 FROM information_schema.columns WHERE table_name=%s AND column_name=%s",
                    (table, vcol))
        if cur.fetchone() is None:
            print(f"  {table}.{vcol}: colonna assente, skip"); continue
        cur.execute(f"SELECT count(*) FROM {table} WHERE {tcol} IS NOT NULL AND length({tcol})>0")
        n = cur.fetchone()[0]
        if DRY:
            print(f"  [dry] {table}.{vcol} ← {tcol}: {n} righe (+ alter dim→768)"); continue
        # ALWAYS change dim to 768 (drop+add is metadata-only, no rewrite) so even
        # empty tables accept future EmbeddingGemma vectors. Then re-embed any rows.
        cur.execute(f"ALTER TABLE {table} DROP COLUMN {vcol}")
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {vcol} vector(768)")
        cur.execute(f"SELECT ctid, {tcol} FROM {table} WHERE {tcol} IS NOT NULL AND length({tcol})>0")
        rows = cur.fetchall()
        done = 0
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            vecs = embed([t for _, t in batch])
            for (ctid, _), v in zip(batch, vecs):
                cur.execute(f"UPDATE {table} SET {vcol} = %s::vector WHERE ctid = %s::tid",
                            (vec_literal(v), str(ctid)))
            done += len(batch)
        conn.commit()
        print(f"  {table}.{vcol}: dim→768, {done} righe reindicizzate ✓")
    cur.close(); conn.close()


if __name__ == "__main__":
    main()
