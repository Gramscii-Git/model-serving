"""Local document parsing — DUE motori, scelti per documento/pagina:

- Docling (TableFormer + `PdfPipelineOptions`): PDF/pagine DIGITALI con text layer —
  tabelle ricostruite cella per cella, figure come data-URI (2026-07-29: sostituisce
  PyMuPDF `get_text('blocks')`, che scollegava le celle dalle intestazioni). PyMuPDF
  (fitz) resta solo per il ROUTING (`_is_digital`, text layer sufficiente sì/no):
  istantaneo, e non deve pesare quanto la conversione vera.
- dots.mocr (llama.cpp su DOTS_OCR_URL): SCANSIONI e moduli — layout VLM,
  markdown in reading order, tabelle HTML→GFM, formule LaTeX, crop figure.
  Input alla RICETTA misurata ~2,5 MP (vedi DOTS_TARGET_PIXELS).

PDF (base64) -> {text, page_count, ocr_pages, engine} — the shape the worker
expects. Nessun fallback silenzioso tra motori: i fallimenti devono emergere.
Docling ora serve DUE ruoli: estrazione digitale (sopra) e chunker (/chunk,
HybridChunker, in fondo al file) — istanze separate, config diverse.
"""
import base64
import io
import json
import logging
import math
import os
import re
import tempfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF — fast text-layer + embedded-image extraction for DIGITAL PDFs
import httpx
import pypdfium2 as pdfium
from PIL import Image  # solo per il resample LANCZOS di _resize_for_dots
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from docling.document_converter import DocumentConverter  # used ONLY by the /chunk HybridChunker

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("docling-extract")

app = FastAPI(title="Docling Extraction", version="2.0")

# Thread della pipeline docling. Il default della libreria e' 4; qui si tiene conto
# dei core reali lasciando margine ai model server sempre accesi.
DOCLING_NUM_THREADS = int(os.getenv("DOCLING_NUM_THREADS", str(max(4, (os.cpu_count() or 8) - 4))))

# ---------------------------------------------------------------------------
# Motore SCANSIONI: dots.mocr (1.7B doc-layout VLM, stronger multilingual),
# servito da llama.cpp su DOTS_OCR_URL — accurate per-element bboxes (so figure
# crops are real, not black) + tables as HTML, formulas as LaTeX, text in
# reading order. We run its layout mode, then assemble markdown ourselves and
# crop each `Picture` bbox from the rendered page (embedded as a data: URL; the
# worker moves those into the DB). Le pagine con text layer NON passano da qui:
# vanno sul ramo PyMuPDF (più sotto).
# ---------------------------------------------------------------------------
DOTS_OCR_URL = os.getenv("DOTS_OCR_URL", "http://127.0.0.1:8016/v1")
# 200 DPI = official dots.ocr default (load_images_from_pdf dpi=200). pdfium
# scale = DPI/72 → 2.78. Il render nativo viene poi riportato a ~2,5 MP da
# _resize_for_dots (vedi DOTS_TARGET_PIXELS) prima di entrare nel modello.
DOTS_SCALE = float(os.getenv("DOTS_IMAGES_SCALE", "5.56"))  # ~400dpi: downscale da sorgente nitida → calligrafia leggibile a 2,5MP
# RICETTA DOTS, misurata empiricamente (2026-07): input ~2,5 megapixel, colore
# RGB nativo, NESSUN filtro contrasto/binarizzazione. Misure: a ~6 MP il layout
# degenera (pagina intera classificata 'Picture'), sotto ~1,5 MP l'OCR collassa,
# i filtri di contrasto peggiorano. Solo downscale: MAI upscale oltre il nativo.
DOTS_TARGET_PIXELS = 2_500_000
# Split delle pagine marcatamente LANDSCAPE (tipicamente una doppia A4 su A3, moduli da
# scanner): a 2,5MP la pagina intera è al limite di risoluzione e l'OCR è INSTABILE
# (misurato 2026-07-23 su proposta d'acquisto A3: 1 run su 3 collassa — date perse, CF
# a caso; + allucinazione città "BULGIA"). Splittando in due metà verticali, ogni metà A4
# ha ~1,4× la risoluzione lineare → OCR stabile (3/3 run) e città letta giusta. Le A4
# portrait (ratio ~0,71) NON si toccano. Soglia geometrica, nessun vocabolario di contenuto.
DOTS_WIDE_RATIO = float(os.getenv("DOTS_SPLIT_RATIO", "1.3"))
# Official recommendation for document parsing: max_new_tokens=24000 (prevents
# truncation on dense/layout-heavy pages). It's a cap, not a target — normal
# pages stop at EOS. VINCOLO DI DEPLOYMENT: questo tetto ha senso SOLO se il
# server :8016 gira al contesto nativo del modello — llama-server -c 32768 (i
# ~3,5k token visivi a 2,5MP + fino a 24000 di output ci stanno). Con un -c più
# piccolo (era 8192) le pagine dense troncavano; ora _dots_infer fallisce forte
# su finish_reason='length' invece di ricadere in silenzio (verificato 2026-07-23).
DOTS_MAX_TOKENS = int(os.getenv("DOTS_MAX_TOKENS", "24000"))

# Un secondo lettore per le sole regioni che dots classifica come Picture
# senza trascriverne niente. Misurato (2026-08-28) su una scansione con
# carta d'identità e tessera sanitaria: dots trascrive il primo riquadro e
# chiama figure gli altri due, che contengono il retro della carta e la
# tessera — 12 valori su 17 letti da dots, 16 dal secondo lettore, e nessun
# valore sfugge a entrambi. Sui soli ritagli costa 7s contro i 4s di dots.
# Vuoto: le figure restano figure e il servizio si comporta come prima.
# Impostato, un lettore che non risponde è un errore: nessun fallback
# silenzioso fra motori, come per il resto di questo file.
NARRATOR_URL = os.getenv("NARRATOR_URL", "")
# Quello che il prompt fa dire quando nel ritaglio non c'è testo.
NARRATOR_NOTHING = "NO TEXT"
# La card di Qwen3.5-4B con il thinking spento, che è come lo serve SDG.
NARRATOR_SAMPLING = {
    "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0,
    "presence_penalty": 1.5, "repeat_penalty": 1.0, "seed": 0,
}
NARRATOR_MAX_TOKENS = int(os.getenv("NARRATOR_MAX_TOKENS", "2000"))
PROMPTS_DIR = Path(__file__).with_name("prompts")


def _prompt(name: str, values: dict[str, str]) -> str:
    template = (PROMPTS_DIR / name).read_text(encoding="utf-8")
    placeholders = set(re.findall(r"\{[a-z_]+\}", template))
    expected = {"{" + key + "}" for key in values}
    if placeholders != expected:
        raise RuntimeError(
            f"{name} placeholders are {sorted(placeholders)}, "
            f"expected {sorted(expected)}"
        )
    return template.format(**values)


def _resize_for_dots(img):
    """Applica la RICETTA dots al render di pagina: scala sqrt(target/(W*H))
    SOLO se il nativo supera DOTS_TARGET_PIXELS (mai upscale), aspect ratio
    conservato, nessun filtro tonale. Va usata in OGNI punto in cui una pagina
    viene renderizzata per dots (_dots_extract e /book/page)."""
    w, h = img.size
    if w * h > DOTS_TARGET_PIXELS:
        s = (DOTS_TARGET_PIXELS / (w * h)) ** 0.5
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    return img


def _collect(choice: dict, scores: Optional[list]) -> None:
    """I token del modello con la loro probabilità, in coda a `scores`.

    Concatenati, i token SONO l'uscita grezza del modello: un valore letto
    si ritrova lì dentro, e i token che lo coprono dicono quanto il modello
    era sicuro di averlo letto. Silenzioso quando nessuno le ha chieste."""
    if scores is None:
        return
    content = ((choice.get("logprobs") or {}).get("content")) or []
    for token in content:
        text = token.get("token")
        logprob = token.get("logprob")
        if text is None or logprob is None:
            continue
        scores.append({"text": text, "confidence": math.exp(logprob)})


def _dots_infer(
    img, *, temperature: float, source_language: str,
    output_language: str, category: str, top_p: Optional[float] = None,
    scores: Optional[list] = None,
) -> str:
    """Una chiamata layout a dots.mocr via HTTP (llama.cpp su DOTS_OCR_URL).
    VINCOLO: image_url PRIMA del testo nel content array — il modello è
    allenato con i token immagine in testa al turno utente; col testo prima
    risponde markdown non strutturato invece del JSON-layout."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {
        "temperature": temperature,
        "max_tokens": DOTS_MAX_TOKENS,
        # Quanto il modello era sicuro di ogni token, nella stessa chiamata
        # e senza costo: è l'unico modo che un lettore locale ha di dire
        # quali campi non ha capito, e senza di esso una lettura senza
        # errori e una piena di errori si presentano identiche.
        **({"logprobs": True, "top_logprobs": 1} if scores is not None else {}),
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": _prompt("dots_layout.md", {
                "source_language": source_language,
                "output_language": output_language,
                "category": category,
            })},
        ]}],
    }
    if top_p is not None:
        payload["top_p"] = top_p
    # 600s: le pagine dense possono generare migliaia di token (DOTS_MAX_TOKENS
    # è un tetto anti-troncamento, non un target) — un timeout stretto creerebbe
    # fallimenti che il vecchio path in-process non aveva.
    resp = httpx.post(f"{DOTS_OCR_URL}/chat/completions", timeout=600.0, json=payload)
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    content = choice["message"].get("content") or ""
    if not content.strip():
        raise RuntimeError(f"dots.mocr HTTP returned empty content (finish={choice.get('finish_reason')})")
    # Troncamento = documento letto SOLO in parte: mai un modulo/estrazione parziale
    # in silenzio (regola 1). llama.cpp riempie n_ctx e ferma con finish_reason='length';
    # senza questo controllo il JSON di layout troncato faceva fallire il parse a valle,
    # che ricadeva silenziosamente sul testo grezzo troncato. Falliamo forte indicando la
    # leva: il server :8016 deve girare al contesto nativo del modello (-c 32768).
    _collect(choice, scores)
    if choice.get("finish_reason") == "length":
        raise RuntimeError(
            "dots.mocr output TRONCATO (finish_reason=length): la pagina ha saturato il "
            "contesto del server :8016 e NON è stata letta per intero. Verificare che "
            "llama-server giri con -c 32768 (max_length nativo di dots.mocr); se già così, "
            "la pagina è troppo densa per una singola chiamata (valutare lo split).")
    return content


class _TableMD(HTMLParser):
    """Minimal HTML-table -> GFM-markdown converter (dots.ocr emits tables as
    HTML; markdown tables render with our existing remark-gfm + bootstrap styling).
    Merged cells (rowspan/colspan) are flattened — markdown can't express them."""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._buf, self._incell = [], None, [], False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._buf, self._incell = [], True

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None:
            self._row.append(" ".join("".join(self._buf).split()))
            self._incell = False
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._incell:
            self._buf.append(data)


def _html_table_to_md(html: str) -> str:
    parser = _TableMD()
    try:
        parser.feed(html)
    except Exception:
        return html
    rows = [r for r in parser.rows if r]
    if not rows:
        return html
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    esc = lambda c: c.replace("|", "\\|")
    out = ["| " + " | ".join(esc(c) for c in rows[0]) + " |",
           "|" + "|".join(["---"] * ncol) + "|"]
    out += ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[1:]]
    return "\n".join(out)


def _narrator_reads(crop, *, source_language: str, output_language: str,
                    category: str, scores: Optional[list] = None) -> str:
    """Il testo di un ritaglio che il lettore di layout ha lasciato muto.

    Chiamato solo sulle regioni che dots ha chiamato Picture senza
    trascriverle: il layout resta suo, la lettura di quelle regioni passa a
    un modello che le legge. Stringa vuota quando nessun narratore è
    configurato o quando nel ritaglio non c'è testo."""
    if not NARRATOR_URL:
        return ""
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {
        **NARRATOR_SAMPLING,
        "max_tokens": NARRATOR_MAX_TOKENS,
        **({"logprobs": True, "top_logprobs": 1} if scores is not None else {}),
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": _prompt("picture_transcription.md", {
                "source_language": source_language,
                "output_language": output_language,
                "category": category,
            })},
        ]}],
    }
    try:
        resp = httpx.post(
            f"{NARRATOR_URL}/chat/completions", timeout=600.0, json=payload
        )
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"il secondo lettore non ha risposto: {error}",
        ) from error
    if choice.get("finish_reason") == "length":
        raise HTTPException(
            status_code=502,
            detail="il secondo lettore ha esaurito i token su un ritaglio",
        )
    said = (choice["message"]["content"] or "").strip()
    if said == NARRATOR_NOTHING:
        return ""
    _collect(choice, scores)
    return said


def _dots_page_to_md(
    layout_text: str, img, page_idx: int, *,
    source_language: str = "", output_language: str = "", category: str = "",
    scores: Optional[list] = None,
) -> tuple[str, list, list, list]:
    """Turn one page's dots.ocr layout JSON into markdown; crop Picture bboxes
    from `img` and embed them as data: URLs. Returns (markdown, figures), each
    figure carrying its page and its bbox in page coordinates — the physical
    provenance, in the same order the images appear inline."""
    match = re.search(r"\[\s*\{.*\}\s*\]", layout_text, re.DOTALL)
    if not match:
        return layout_text.strip(), [], [], []
    try:
        elements = json.loads(match.group(0))
    except Exception:
        return layout_text.strip(), [], [], []

    width, height = img.size
    boxes = [e["bbox"] for e in elements if e.get("bbox")]
    sx = sy = 1.0
    if boxes:  # dots.ocr emits original-image coords, but guard against rescale
        mx = max(max(b[0], b[2]) for b in boxes)
        my = max(max(b[1], b[3]) for b in boxes)
        if mx > width * 1.2:
            sx = width / mx
        if my > height * 1.2:
            sy = height / my

    def scaled(raw):
        x1, y1, x2, y2 = (
            int(raw[0] * sx), int(raw[1] * sy),
            int(raw[2] * sx), int(raw[3] * sy),
        )
        return [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]

    parts, figures, tables, formulas = [], [], [], []
    for e in elements:
        cat = e.get("category")
        text = (e.get("text") or "").strip()
        if cat in ("Page-header", "Page-footer"):
            continue
        if cat == "Title":
            parts.append(f"# {text}")
        elif cat == "Section-header":
            parts.append(f"## {text}")
        elif cat == "Formula":
            # dots.ocr may already wrap the LaTeX in $…$ or $$…$$ — strip any
            # existing delimiters, then emit one clean display block for KaTeX.
            f = text.strip().strip("$").strip()
            if not f or not e.get("bbox"):
                raise HTTPException(
                    status_code=422,
                    detail="dots.ocr returned an incomplete formula",
                )
            parts.append(f"$$\n{f}\n$$")
            formulas.append({
                "page": page_idx + 1,
                "bbox": scaled(e["bbox"]),
                "content": f,
                "source": f,
            })
        elif cat == "Table":
            if not text or not e.get("bbox"):
                raise HTTPException(
                    status_code=422,
                    detail="dots.ocr returned an incomplete table",
                )
            parts.append(_html_table_to_md(text) if "<" in text else text)
            tables.append({
                "page": page_idx + 1,
                "bbox": scaled(e["bbox"]),
                "caption": None,
                "header_rows": 1,
            })
        elif cat == "Picture":
            if not e.get("bbox"):
                raise HTTPException(
                    status_code=422,
                    detail="dots.ocr returned an unlocated picture",
                )
            x1, y1, x2, y2 = scaled(e["bbox"])
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crop = img.crop((x1, y1, x2, y2))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            figures.append({"page": page_idx + 1, "bbox": [x1, y1, x2, y2]})
            parts.append(f"![Figura {page_idx + 1}.{len(figures)}](data:image/png;base64,{b64})")
            # Una regione che il layout ha chiamato figura senza trascriverla
            # è testo che nessuno ha letto: su una scansione di documenti
            # d'identità sono il retro della carta e la tessera sanitaria.
            # La figura resta, perché è la provenienza; il testo si aggiunge.
            if not text:
                read = _narrator_reads(
                    crop,
                    source_language=source_language,
                    output_language=output_language,
                    category=category,
                    scores=scores,
                )
                if read:
                    parts.append(read)
        elif text:  # Text, List-item, Caption, Footnote
            parts.append(text)
    return "\n\n".join(parts), figures, tables, formulas


def _dots_segments_for_page(page) -> list:
    """Immagini a 2,5MP da dare a dots per UNA pagina: una sola per una pagina normale,
    DUE (sinistra, destra) per una pagina marcatamente landscape (doppia A4 su A3). Render
    nitido @DOTS_SCALE, poi crop+resize per metà — la ricetta 'sorgente nitida → 2,5MP'
    resta identica su ogni segmento. Ordine sx→dx = ordine di lettura del modulo."""
    full = page.render(scale=DOTS_SCALE).to_pil().convert("RGB")
    w, h = full.size
    if h == 0 or w / h <= DOTS_WIDE_RATIO:
        return [_resize_for_dots(full)]
    mid = w // 2
    return [_resize_for_dots(full.crop((0, 0, mid, h))),
            _resize_for_dots(full.crop((mid, 0, w, h)))]


# ── Mistral Document AI (OCR cloud, opt-in per progetto) ─────────────────────
# Alternativa a dots.ocr scelta dal progetto (FORMS_OCR_ENGINE=mistral). È CLOUD:
# il PDF ESCE dalla macchina, quindi non è mai il default e la chiave arriva per
# richiesta — mai da un env globale, mai a log.
# SDK ufficiale (mistralai>=2.7) e non REST a mano: i parametri sono tipizzati e
# seguono le versioni del modello senza doverli rincorrere.
MISTRAL_OCR_MODEL = os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-latest")


# Schema dei CAMPI del modulo per `document_annotation_format`: è la stessa struttura
# che il DSL a righe rappresenta (`- [text] Label :: valore`), quindi il JSON si
# converte in DSL senza perdita e `compila()` costruisce l'HTML come sempre.
# Con questo, l'estrazione dei campi la fa il modello OCR in UNA chiamata: lo
# strutturatore separato (35B) non serve più su questo percorso.
_FORM_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "form_fields",
        "schema": {
            "type": "object",
            "properties": {
                "sections": {
                    "type": "array",
                    "description": "Sections of the paper form, in the order they appear.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string",
                                      "description": "Printed heading of the section; empty if the fields are not grouped."},
                            "fields": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "type": {"type": "string",
                                                 "enum": ["text", "textarea", "number", "date",
                                                          "checkbox", "radio", "select"]},
                                        "label": {"type": "string",
                                                  "description": "ONLY the printed caption, never the handwritten value."},
                                        "value": {"type": "string",
                                                  "description": "The value written on paper, verbatim. Empty if blank. For checkbox use 'x' when ticked."},
                                        "options": {"type": "array", "items": {"type": "string"},
                                                    "description": "Choices for radio/select; prefix the chosen one with '*'."},
                                        "required": {"type": "boolean"},
                                    },
                                    "required": ["type", "label", "value"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["title", "fields"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["sections"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def _annotation_prompt(
    source_language: str, output_language: str, category: str,
) -> str:
    return _prompt("form_annotation.md", {
        "source_language": source_language,
        "output_language": output_language,
        "category": category,
    })


def _json_to_dsl(dati: dict) -> str:
    """JSON dei campi → DSL a righe, lo stesso formato che `compila()` già sa rendere
    in HTML. Nessuna riga persa: un campo senza label diventerebbe invisibile, quindi
    si scarta esplicitamente solo ciò che non ha nemmeno un tipo."""
    righe = []
    for sez in (dati.get("sections") or []):
        titolo = (sez.get("title") or "").strip()
        if titolo:
            righe.append(f"## {titolo}")
        for campo in (sez.get("fields") or []):
            tipo = (campo.get("type") or "text").strip()
            label = (campo.get("label") or "").strip()
            if not label:
                continue
            marca = f"{tipo} required" if campo.get("required") else tipo
            opzioni = campo.get("options") or []
            valore = " | ".join(opzioni) if opzioni else (campo.get("value") or "")
            righe.append(f"- [{marca}] {label} :: {valore}")
    return "\n".join(righe)


def _mistral_bbox(item) -> list[int] | None:
    values = [
        getattr(item, "top_left_x", None),
        getattr(item, "top_left_y", None),
        getattr(item, "bottom_right_x", None),
        getattr(item, "bottom_right_y", None),
    ]
    if all(value is None for value in values):
        return None
    if any(not isinstance(value, (int, float)) for value in values):
        raise HTTPException(
            status_code=502, detail="Mistral OCR returned an incomplete bounding box"
        )
    return [round(value) for value in values]


def _mistral_extract(
    pdf_bytes: bytes,
    api_key: str,
    *,
    source_language: str,
    output_language: str,
    category: str,
    annota_modulo: bool = False,
) -> tuple[str, int, dict, list, list, list]:
    """OCR via Mistral Document AI. Ritorna (markdown, n_pagine, diagnostica).

    Parametri scelti per i MODULI:
      table_format=None    — tabelle INLINE nel markdown. Con 'html' finiscono in un
                             campo separato e il testo passato allo strutturatore perde
                             proprio i dati compilati, che in un modulo stanno nelle
                             tabelle (verificato sul PDF reale il 2026-07-26).
      include_blocks=True  — blocchi etichettati (title/table/signature/...) con
                             bounding box in ordine di lettura: è la struttura che lo
                             strutturatore deve ricostruire a valle. Richiede OCR 4:
                             sui modelli più vecchi l'array torna vuoto, e la
                             diagnostica lo rende visibile invece di lasciarlo credere.
      confidence_scores_granularity='page' — dice DOVE l'OCR è incerto; senza, una
                             pagina illeggibile è indistinguibile da una vuota.
    Nessun fallback su dots: se il cloud fallisce, l'errore risale (regola 1)."""
    from mistralai.client import Mistral

    client = Mistral(api_key=api_key)
    extra = {}
    if annota_modulo:
        # UNA chiamata fa OCR + estrazione campi: su questo percorso lo strutturatore
        # separato non serve. La lingua si dichiara nel prompt perché l'API non ha un
        # parametro dedicato.
        extra["document_annotation_format"] = _FORM_SCHEMA
        extra["document_annotation_prompt"] = _annotation_prompt(
            source_language, output_language, category
        )
    try:
        risposta = client.ocr.process(
            model=MISTRAL_OCR_MODEL,
            document={
                "type": "document_url",
                "document_url": "data:application/pdf;base64," + base64.b64encode(pdf_bytes).decode(),
            },
            include_blocks=True,
            confidence_scores_granularity="page",
            include_image_base64=True,
            **extra,
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Mistral OCR: {e}") from e

    pagine = getattr(risposta, "pages", None) or []
    parti, blocchi, confidenze, tabelle = [], 0, [], 0
    figures, tables, formulas = [], [], []
    for pg in pagine:
        page_index = getattr(pg, "index", None)
        if not isinstance(page_index, int):
            raise HTTPException(
                status_code=502, detail="Mistral OCR returned a page without an index"
            )
        page = page_index + 1
        markdown = getattr(pg, "markdown", "") or ""
        for image in getattr(pg, "images", None) or []:
            image_id = getattr(image, "id", "")
            encoded = getattr(image, "image_base64", None)
            if not image_id or not isinstance(encoded, str) or not encoded:
                raise HTTPException(status_code=502,
                                    detail="Mistral OCR omitted an extracted image")
            suffix = Path(image_id).suffix.lower()
            media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                     ".png": "image/png", ".webp": "image/webp"}.get(suffix)
            if media is None:
                raise HTTPException(status_code=502,
                                    detail=f"Mistral OCR returned unsupported image {image_id}")
            data_url = encoded if encoded.startswith("data:") else f"data:{media};base64,{encoded}"
            markdown, replaced = re.subn(
                rf"(\]\(){re.escape(image_id)}(\))", rf"\g<1>{data_url}\g<2>",
                markdown,
            )
            if replaced != 1:
                raise HTTPException(status_code=502,
                                    detail=f"Mistral OCR did not place image {image_id}")
            figures.append({
                "page": page,
                "bbox": _mistral_bbox(image),
            })
        parti.append(markdown)
        page_blocks = getattr(pg, "blocks", None) or []
        blocchi += len(page_blocks)
        for block in page_blocks:
            kind = getattr(block, "type", "")
            if kind not in {"table", "equation"}:
                continue
            physical = {
                "page": page,
                "bbox": _mistral_bbox(block),
            }
            if kind == "table":
                tables.append({**physical, "caption": None, "header_rows": 1})
            else:
                content = getattr(block, "content", "") or ""
                if not isinstance(content, str) or not content.strip():
                    raise HTTPException(
                        status_code=502,
                        detail="Mistral OCR returned an empty equation block",
                    )
                formulas.append({
                    **physical,
                    "content": content.strip(),
                    "source": content.strip(),
                })
        tabelle += len(getattr(pg, "tables", None) or [])
        cs = getattr(pg, "confidence_scores", None)
        media = getattr(cs, "average_page_confidence_score", None) if cs else None
        if media is not None:
            confidenze.append(media)
    diag = {
        "model": getattr(risposta, "model", None),
        "blocks": blocchi,
        "tables": tabelle,
        "confidence_media": (sum(confidenze) / len(confidenze)) if confidenze else None,
    }
    if annota_modulo:
        ann = getattr(risposta, "document_annotation", None)
        if isinstance(ann, str):
            ann = json.loads(ann)
        if ann:
            diag["form_dsl"] = _json_to_dsl(ann)
            diag["form_campi"] = sum(len(s.get("fields") or []) for s in (ann.get("sections") or []))
        else:
            # Annotazione chiesta e non arrivata: dirlo, non far credere che il modulo
            # non avesse campi.
            diag["form_dsl"] = ""
            diag["annotation_error"] = "document_annotation vuota"
    return ("\n\n".join(x for x in parti if x.strip()), len(pagine), diag,
            figures, tables, formulas)


def _dots_extract(
    pdf_bytes: bytes, source_language: str, output_language: str, category: str,
) -> tuple[str, int, list, list, list, dict]:
    """Full scan extraction with dots.mocr. Renders each page, runs layout, and
    assembles markdown + figure crops. Le pagine larghe (doppia A4) sono lette in due
    segmenti (vedi _dots_segments_for_page) e riconcatenate come UNA pagina. Returns
    (markdown, page_count, figure_count) — page_count = pagine reali, non segmenti."""
    pdf = pdfium.PdfDocument(pdf_bytes)
    pages, all_figures, all_tables, all_formulas = [], [], [], []
    # Ogni token che i due lettori hanno prodotto, in ordine, con quanto ne
    # erano sicuri. Concatenati sono la loro uscita grezza, in cui un valore
    # si ritrova: è così che a valle si sa quali campi guardare.
    scores: list = []
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            segments = _dots_segments_for_page(page)
            page.close()
            seg_md = []
            for image in segments:
                # Greedy, come l'altra chiamata a questo stesso modello:
                # misurato su tre scansioni di documenti d'identità, a
                # temperature 0 la lettura è riproducibile al byte, a 0.1
                # cambia a ogni corsa e cambia SOLO le coordinate dei
                # riquadri — il testo letto è identico. Irriproducibilità
                # senza guadagno.
                text = _dots_infer(
                    image, temperature=0.0,
                    source_language=source_language,
                    output_language=output_language,
                    category=category,
                    scores=scores,
                )
                md, figs, tables, formulas = _dots_page_to_md(
                    text, image, index,
                    source_language=source_language,
                    output_language=output_language,
                    category=category,
                    scores=scores,
                )
                seg_md.append(md)
                all_figures.extend(figs)
                all_tables.extend(tables)
                all_formulas.extend(formulas)
            pages.append("\n\n".join(seg_md))
    finally:
        pdf.close()
    at, spans = 0, []
    for token in scores:
        spans.append({
            "text": token["text"],
            "confidence": token["confidence"],
            "start_index": at,
        })
        at += len(token["text"])
    confidence = {
        "text": "".join(token["text"] for token in scores),
        "tokens": spans,
    }
    return ("\n\n".join(pages), len(pages), all_figures, all_tables,
            all_formulas, confidence)


# ---------------------------------------------------------------------------
# DIGITAL PDFs — fast text-layer extraction with PyMuPDF (no dots.ocr VLM).
# A digital PDF carries text as a real text layer and figures as embedded image
# objects with known bboxes, so we extract text + crop each figure in
# milliseconds — no per-page layout VLM. Used for the "text"/auto-digital modes;
# scanned PDFs (no text layer) still need dots.ocr.
# ---------------------------------------------------------------------------
# Soglia text layer: sotto questa media di caratteri per pagina il testo
# estraibile è rumore (numeri di pagina, artefatti) e la pagina è una SCANSIONE.
# Usata da _is_digital (media sulle prime pagine) e dal routing per-pagina di
# /book/page (pagina singola).
MIN_TEXTLAYER_CHARS = 30


def _is_digital(pdf_bytes: bytes, sample_pages: int = 5,
                min_avg_chars: int = MIN_TEXTLAYER_CHARS) -> bool:
    """True when the PDF has a real text layer (vs a scan): samples the first
    pages and checks the average extracted-text length per page."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception:
        return False
    try:
        n = min(len(doc), sample_pages)
        if n == 0:
            return False
        total = sum(len(doc[i].get_text().strip()) for i in range(n))
        return (total / n) >= min_avg_chars
    finally:
        doc.close()


_document_converter: "DocumentConverter | None" = None


def _get_document_converter() -> DocumentConverter:
    """Docling con TableFormer per il ramo DIGITALE (2026-07-29): `get_text('blocks')`
    scollegava le celle dalle intestazioni — misurato su INVALSI p22, anni e regioni
    separati dai valori — e `find_tables()` di PyMuPDF non e' un'alternativa (celle vuote
    sui grafici, righe schiacciate con `<br>` sulle tabelle vere). TableFormer ricostruisce
    la tabella con ogni valore nella cella giusta (verificato su ISTAT p28).
    `generate_picture_images=True` fa emettere le figure come data-URI in
    `export_to_markdown` — stesso formato del ramo dots.ocr, stesso contratto verso
    `persistEmbeddedImagesToDb` a valle."""
    global _document_converter
    if _document_converter is None:
        from docling.document_converter import PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.accelerator_options import AcceleratorOptions
        # Il default di docling e' num_threads=4, che su questa macchina (14 core) lascia
        # ferma la parte CPU della pipeline: rendering pagina, parsing, serializzazione.
        # Il device resta AUTO, che su Mac risolve a MPS: i modelli neurali (layout,
        # TableFormer) restano sulla GPU. DOCLING_NUM_THREADS lascia margine agli altri
        # servizi sempre accesi, che devono restare reattivi durante un'estrazione.
        opts = PdfPipelineOptions(
            generate_picture_images=True,
            do_formula_enrichment=True,
            accelerator_options=AcceleratorOptions(num_threads=DOCLING_NUM_THREADS))
        _document_converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return _document_converter


def _docling_extract_page(pdf_path: str, pno: int) -> tuple[str, int]:
    """Markdown di UNA pagina (tabelle GFM via TableFormer, figure data-URI). `pno` è
    0-based come nel resto del server; docling conta le pagine da 1. Usata dal loop
    per-pagina di /book/page: la conversione per singola pagina, non del libro intero,
    conserva il checkpoint/resume atomico già costruito per il ramo dots.ocr — una
    tabella a cavallo di due pagine resta divisa, com'era già prima di questo fix."""
    from docling_core.types.doc.base import ImageRefMode
    doc = _get_document_converter().convert(pdf_path, page_range=(pno + 1, pno + 1)).document
    return doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED), len(doc.pictures)


def _where(item, doc, paginated: bool = True) -> dict:
    """An element's page and bbox, in page coordinates with the origin at the
    top left. Empty when docling recorded no provenance: the block stays,
    without pretending to know where it came from."""
    if not paginated or not item.prov:
        return {"page": None, "bbox": None}
    prov = item.prov[0]
    if prov.page_no not in doc.pages:
        return {"page": None, "bbox": None}
    box = prov.bbox.to_top_left_origin(doc.pages[prov.page_no].size.height)
    return {"page": prov.page_no,
            "bbox": [round(box.l), round(box.t), round(box.r), round(box.b)]}


def _header_rows(table) -> int:
    """How many rows at the top of a table are its head.

    Markdown can express exactly ONE — the row above the dashes — while a
    statistical table usually has two: "Paesi" spanning the columns, and the
    country names under it. Downstream a table too long for one chunk is cut,
    and every piece has to carry the WHOLE head: a row of numbers without the
    country it belongs to is not a shorter answer, it is a different one.

    `end_row_offset_idx` is exclusive, so the maximum IS the count."""
    heads = [c.end_row_offset_idx for c in table.data.table_cells if c.column_header]
    return max(heads) if heads else 1


def _docling_elements(doc, paginated: bool = True) -> tuple[list, list, list]:
    from docling_core.types.doc import DocItemLabel

    figures = [_where(picture, doc, paginated) for picture in doc.pictures]
    tables = [{**_where(table, doc, paginated),
               "caption": table.caption_text(doc) or None,
               "header_rows": _header_rows(table)}
              for table in doc.tables]
    formulas = []
    for item in doc.texts:
        if item.label != DocItemLabel.FORMULA:
            continue
        raw_content = item.text
        if not isinstance(raw_content, str):
            raw_content = ""
        content = raw_content.strip()
        if not content or "formula-not-decoded" in content:
            raise HTTPException(
                status_code=422, detail="Docling could not decode a detected formula"
            )
        source = item.orig.strip() if isinstance(item.orig, str) else ""
        if not source:
            raise HTTPException(
                status_code=422,
                detail="Docling could not preserve a detected formula source",
            )
        formulas.append({
            **_where(item, doc, paginated),
            "content": content,
            "source": source,
        })
    return figures, tables, formulas


def _docling_extract_document(pdf_bytes: bytes) -> tuple[str, int, list, list, list]:
    """Markdown dell'INTERO PDF in una sola conversione (tabelle GFM, figure data-URI),
    plus one list for the figures and one for the tables, each carrying page and
    bbox — the physical provenance of each block, in the same order they appear
    inline in the markdown, which is how the lists are married downstream.
    A table also carries the caption ITS AUTHOR WROTE ("Tavola 1.1 Indici della
    produzione manifatturiera..."), which downstream is the only thing that says
    what a grid of numbers is about and which no model may invent, and how many
    rows at the top are its head, which markdown alone cannot say.
    Usata dal path sincrono /extract (mode=text/auto su PDF digitali): qui non serve
    checkpoint per pagina come in /book/page, quindi una conversione unica evita di
    ripagare il caricamento del modello per ogni pagina. `DocumentStream` legge i byte
    già in memoria — nessun file temporaneo (verificato: identico a convertire da path)."""
    import io
    from docling.datamodel.base_models import DocumentStream
    from docling_core.types.doc.base import ImageRefMode
    src = DocumentStream(name="doc.pdf", stream=io.BytesIO(pdf_bytes))
    doc = _get_document_converter().convert(src).document
    md = doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
    figures, tables, formulas = _docling_elements(doc)
    return md, doc.num_pages(), figures, tables, formulas


def _docling_extract_file(data: bytes, filename: str) -> tuple[str, list, list, list]:
    from docling.datamodel.base_models import DocumentStream
    from docling_core.types.doc.base import ImageRefMode

    source = DocumentStream(name=filename, stream=io.BytesIO(data))
    doc = _get_document_converter().convert(source).document
    markdown = doc.export_to_markdown(image_mode=ImageRefMode.EMBEDDED)
    figures, tables, formulas = _docling_elements(doc, paginated=False)
    if Path(filename).suffix.lower() == ".xlsx":
        formula_markdown, formulas = _xlsx_formulas(data)
        if formula_markdown:
            markdown = f"{markdown}\n\n{formula_markdown}"
    return markdown, figures, tables, formulas


def _xlsx_formulas(data: bytes) -> tuple[str, list]:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), data_only=False, read_only=True)
    markdown: list[str] = []
    formulas: list[dict] = []
    try:
        for sheet in workbook.worksheets:
            found = [cell for row in sheet.iter_rows() for cell in row
                     if cell.data_type == "f"]
            if not found:
                continue
            markdown.append(f"## {sheet.title}")
            for cell in found:
                content = f"{cell.coordinate}: {cell.value}"
                markdown.append(f"```formula\n{content}\n```")
                formulas.append({
                    "page": None,
                    "bbox": None,
                    "label": f"{sheet.title}!{cell.coordinate}",
                    "content": content,
                    "source": str(cell.value),
                })
    finally:
        workbook.close()
    return "\n\n".join(markdown), formulas


class ExtractRequest(BaseModel):
    pdf_base64: str
    # Extraction mode: "auto" (text layer rilevato → fast PyMuPDF path,
    # altrimenti il motore OCR scelto), "text" (force the fast PyMuPDF path),
    # "ocr" (force OCR).
    mode: str = "auto"
    # Motore OCR: "dots" (locale, default) | "mistral" (CLOUD, opt-in del progetto).
    # La chiave arriva QUI e non da un env del server: i progetti sono più d'uno e
    # ognuno porta la propria, che non deve restare depositata sul servizio condiviso.
    ocr_engine: str = "dots"
    mistral_api_key: str = ""
    # Con annotate_form il motore cloud estrae ANCHE la field-list del modulo nella
    # stessa chiamata (niente strutturatore separato a valle).
    annotate_form: bool = False
    source_language: str
    output_language: str
    category: str


class FileExtractRequest(BaseModel):
    file_base64: str
    filename: str
    source_language: str
    output_language: str
    category: str


@app.get("/health")
def health():
    return {"status": "ok", "engine": "docling"}


@app.post("/extract")
def extract(req: ExtractRequest):
    data = base64.b64decode(req.pdf_base64)
    mode = (req.mode or "auto").lower()
    if mode not in ("auto", "text", "ocr"):
        # Modi rimossi (es. "super") devono fallire forte, non degradare in
        # silenzio su un altro motore.
        raise HTTPException(status_code=400, detail=f"unknown mode '{mode}' (auto|text|ocr)")
    motore = (req.ocr_engine or "dots").lower()
    if motore not in ("dots", "mistral"):
        raise HTTPException(status_code=400, detail=f"unknown ocr_engine '{motore}' (dots|mistral)")
    if motore == "mistral" and not (req.mistral_api_key or "").strip():
        # Mai ripiegare su dots in silenzio: chi ha scelto il cloud deve sapere
        # perché non è partito, invece di ricevere un risultato di un altro motore.
        raise HTTPException(status_code=400, detail="ocr_engine=mistral senza mistral_api_key")
    # Fast text-layer path for DIGITAL PDFs (forced via "text", or auto-detected).
    # Milliseconds vs the per-page dots.ocr VLM — and figures are cropped from
    # their embedded bbox, same data: URL format the dots path uses.
    if mode == "text" or (mode == "auto" and _is_digital(data)):
        markdown, page_count, figs, tabs, formulas = _docling_extract_document(data)
        return {"text": markdown, "page_count": page_count, "ocr_pages": 0,
                "figures": figs, "tables": tabs, "formulas": formulas,
                "engine": "docling-table"}
    # Scansioni: motore scelto dal progetto.
    if motore == "mistral":
        markdown, page_count, diag, figs, tabs, formulas = _mistral_extract(
            data, req.mistral_api_key, annota_modulo=bool(req.annotate_form),
            source_language=req.source_language, output_language=req.output_language,
            category=req.category)
        return {"text": markdown, "page_count": page_count, "ocr_pages": page_count,
                "figures": figs, "tables": tabs, "formulas": formulas,
                "engine": "mistral-ocr", "diagnostics": diag}
    # dots.ocr con la RICETTA ~2,5 MP (vedi DOTS_TARGET_PIXELS).
    markdown, page_count, figs, tabs, formulas, confidence = _dots_extract(
        data, req.source_language, req.output_language, req.category
    )
    return {"text": markdown, "page_count": page_count, "ocr_pages": page_count,
            "figures": figs, "tables": tabs, "formulas": formulas,
            "engine": "dots.ocr", "confidence": confidence}


@app.post("/extract-file")
def extract_file(req: FileExtractRequest):
    filename = Path(req.filename).name
    if Path(filename).suffix.lower() not in {".docx", ".xlsx"}:
        raise HTTPException(status_code=400, detail="extract-file accepts docx and xlsx")
    data = base64.b64decode(req.file_base64)
    markdown, figures, tables, formulas = _docling_extract_file(data, filename)
    return {
        "text": markdown,
        "page_count": 0,
        "ocr_pages": 0,
        "figures": figures,
        "tables": tables,
        "formulas": formulas,
        "engine": "docling-structured",
    }


# ---------------------------------------------------------------------------
# Per-page "book" extraction — for large scanned PDFs. A single /extract on a
# whole book is a multi-hour synchronous call that blows past the worker's HTTP
# timeout (undici ~5 min headers timeout). Instead the worker opens the book
# once, then pulls ONE page at a time (each ~17s, well under any timeout),
# persisting incrementally with progress + resume. The uploaded PDF is held in a
# temp file keyed by a content hash.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OpenBook:
    path: str
    source_language: str
    output_language: str
    category: str


_BOOKS: dict[str, OpenBook] = {}


class BookPageRequest(BaseModel):
    book_id: str
    page: int = 0


@app.post("/book/open")
def book_open(req: ExtractRequest):
    import hashlib

    data = base64.b64decode(req.pdf_base64)
    book_id = hashlib.sha1(data).hexdigest()[:16]
    opened = _BOOKS.get(book_id)
    path = opened.path if opened else ""
    if not path or not os.path.exists(path):
        fd, path = tempfile.mkstemp(suffix=".pdf", prefix="book_")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    _BOOKS[book_id] = OpenBook(
        path, req.source_language, req.output_language, req.category
    )
    pdf = pdfium.PdfDocument(path)
    try:
        page_count = len(pdf)
    finally:
        pdf.close()
    # `digital` è informativo per il worker: digital → one fast /extract
    # (PyMuPDF text), scanned → the per-page /book/page loop (che comunque
    # decide da sé pagina per pagina). Honour the upload mode: text→digital,
    # ocr→scan, auto→detect a text layer.
    mode = (getattr(req, "mode", None) or "auto").lower()
    if mode == "text":
        digital = True
    elif mode == "ocr":
        digital = False
    else:
        digital = _is_digital(data)
    return {"book_id": book_id, "page_count": page_count, "digital": digital}


@app.post("/book/page")
def book_page(req: BookPageRequest):
    """Extract ONE page → markdown (figures embedded as data: URLs). Routing
    per-pagina: text layer sufficiente (≥ MIN_TEXTLAYER_CHARS) → PyMuPDF
    istantaneo, altrimenti dots.ocr. Short call so the worker can loop pages
    without hitting an HTTP timeout."""
    opened = _BOOKS.get(req.book_id)
    path = opened.path if opened else ""
    if not opened or not os.path.exists(path):
        # 410, non 200 con markdown vuoto: il worker DEVE vederlo come errore e
        # riaprire il libro, altrimenti salvava pagine vuote in silenzio dopo un
        # riavvio del server (bug 2026-07-10; _BOOKS è in memoria).
        raise HTTPException(status_code=410, detail="book not open (re-open)")
    # Ramo DIGITALE per-pagina: se QUESTA pagina ha un text layer sufficiente, il
    # ROUTING resta PyMuPDF (istantaneo, serve solo a decidere digitale-vs-scansione),
    # ma l'ESTRAZIONE è docling con TableFormer (2026-07-29) — PyMuPDF scollegava le
    # celle dalle intestazioni. Le pagine scansione dello stesso libro proseguono su
    # dots.ocr.
    fdoc = fitz.open(path)
    try:
        digitale = len(fdoc[req.page].get_text().strip()) >= MIN_TEXTLAYER_CHARS
    finally:
        fdoc.close()
    if digitale:
        md, figs = _docling_extract_page(path, req.page)
        return {"markdown": md, "figures": figs, "engine": "docling-table"}
    pdf = pdfium.PdfDocument(path)
    try:
        page = pdf[req.page]
        image = _resize_for_dots(page.render(scale=DOTS_SCALE).to_pil().convert("RGB"))
        page.close()
    finally:
        pdf.close()
    text = _dots_infer(
        image, temperature=0.0,
        source_language=opened.source_language,
        output_language=opened.output_language,
        category=opened.category,
    )
    md, figs, _, _ = _dots_page_to_md(
        text, image, req.page,
        source_language=opened.source_language,
        output_language=opened.output_language,
        category=opened.category,
    )
    # /book/page keeps its count contract: the book flow never uses the
    # provenance, and a consumer typed against a number must keep a number.
    return {"markdown": md, "figures": len(figs), "engine": "dots.ocr"}


@app.post("/book/close")
def book_close(req: BookPageRequest):
    opened = _BOOKS.pop(req.book_id, None)
    path = opened.path if opened else ""
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass
    return {"ok": True}


# ---------------------------------------------------------------------------
# Chunking — the app calls /extract AND /chunk on the same DOCLING_SERVICE_URL,
# so this server exposes both. HybridChunker re-parses the extracted markdown
# into a DoclingDocument and splits by STRUCTURE (headings/tables) rather than
# blind token windows, keeping tables intact and prepending section headings to
# each chunk (`contextualize`) — i.e. header-aware chunking. Built lazily so
# startup (and the extract-only path) doesn't pay the tokenizer load.
#
# TOKENIZER = QUELLO DELL'EMBEDDER, mai quello del modello di chat (fix
# 2026-07-28). Prima contava i token col tokenizer di Qwen3.6-35B: MISURATO che
# EmbeddingGemma tokenizza fino al 20% in piu' sugli stessi testi (it 1.17,
# en 1.20), quindi un chunk «da 2000» poteva valere ~2400 token per l'embedder
# (cap 2048) — ed e' la causa del workaround «splitting oversized chunks +
# averaged sub-embeddings» in embeddings.processor.ts, che media i vettori e
# diluisce il significato. La doc di docling e' esplicita: «it is crucial to
# ensure that the chunker and the embedding model utilize the same tokenizer».
# HybridChunker conta sul testo CONTEXTUALIZED (docling_core hybrid_chunker.py:
# _count_chunk_tokens usa contextualize()), che e' esattamente il testo inviato
# all'embedder: col tokenizer giusto la garanzia e' esatta per costruzione.
#
# MAX_TOKENS = 1933, derivato e non stimato: 2048 (contesto EmbeddingGemma)
# - 10 (prefisso registrato piu' lungo, «task: search result | query: », contati
# col tokenizer vero)
# - 18 di cuscinetto per BOS/EOS e per le divergenze fra il tokenizer HF e quello
#   del GGUF servito su :8204
# - 87 per il breadcrumb che contextualize() antepone DOPO il budget del chunker:
#   il tetto di HybridChunker vale sul corpo, non sul testo finale inviato
#   all'embedder. Massimo misurato su documenti con titolo lungo e gerarchia di
#   intestazioni profonda (rapporti statistici); con titoli corti resta molto sotto.
#
# local_files_only: il repo HF e' gated e il boot non deve dipendere dalla rete
# ne' da un token valido — il tokenizer sta gia' nella cache HF locale. Se manca,
# il primo /chunk fallisce FORTE con questo messaggio, non ripiega su un altro
# tokenizer (il ripiego silenzioso reintrodurrebbe esattamente il mismatch).
# ---------------------------------------------------------------------------
CHUNK_TOKENIZER_MODEL = os.getenv("TOKENIZER_MODEL", "google/embeddinggemma-300m")
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "1933"))
# One chunker per size asked for: building one loads a tokenizer.
_chunkers: dict[int, object] = {}
_md_converter: DocumentConverter | None = None


# Tabelle nei chunk come MARKDOWN GFM, non triplette "riga, colonna = valore" (default di
# HybridChunker). 2026-07-29: le triplette rompono ogni struttura tabellare per l'LLM a
# valle — nessuna riga si allinea più con nessuna colonna. DEVE restare sottoclasse di
# ChunkingDocSerializer (non un serializer qualunque): HybridChunker.segment() fa un
# isinstance esplicito su quella classe per attivare lo split PER RIGHE con
# header+separatore ripetuti su ogni segmento (repeat_table_header=True, già il default) —
# verificato sul sorgente docling_core 2.86.0 e con uno split forzato a 512 token (8 chunk,
# ognuno tabella markdown valida con l'header in testa).
def _get_md_table_serializer_provider():
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer, ChunkingSerializerProvider)
    from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

    class _MdTableChunkSerializer(ChunkingDocSerializer):
        table_serializer: MarkdownTableSerializer = MarkdownTableSerializer()

    class _MdTableProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return _MdTableChunkSerializer(doc=doc)

    return _MdTableProvider()


def _get_chunker(max_tokens: int = 0):
    """The chunker, one per size asked for.

    `max_tokens` is a property of the CORPUS and of the embedder that will
    read it, not of this service: 1900 tokens fills the window and makes a
    vector that is the average of a whole page, while 400 makes a passage
    that answers. A caller that has measured its own corpus says so; one
    that has not gets the default.

    Held per size rather than rebuilt, because building one loads a
    tokenizer."""
    global _md_converter
    wanted = max_tokens or CHUNK_MAX_TOKENS
    if wanted in _chunkers:
        return _chunkers[wanted]
    if True:
        from docling.chunking import HybridChunker
        from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
        from transformers import AutoTokenizer

        try:
            hf_tok = AutoTokenizer.from_pretrained(
                CHUNK_TOKENIZER_MODEL, trust_remote_code=True, local_files_only=True)
        except Exception as e:
            raise RuntimeError(
                f"tokenizer del chunker non disponibile in cache locale: "
                f"{CHUNK_TOKENIZER_MODEL!r}. Deve essere il tokenizer dell'EMBEDDER "
                f"(vedi commento sopra); scaricarlo una volta con accesso HF, mai "
                f"ripiegare su un tokenizer diverso. Causa: {e}") from e
        tokenizer = HuggingFaceTokenizer(tokenizer=hf_tok, max_tokens=wanted)
        _chunkers[wanted] = HybridChunker(
            tokenizer=tokenizer,
            serializer_provider=_get_md_table_serializer_provider())
        if _md_converter is None:
            _md_converter = DocumentConverter()  # default backend parses markdown
    return _chunkers[wanted]


class ChunkRequest(BaseModel):
    text: str
    document_id: Optional[str] = None
    semantic: Optional[bool] = True
    generate_summaries: Optional[bool] = False
    # How big a piece may be, in the embedder's own tokens. Zero means the
    # service's default: a caller that has measured its corpus asks for its
    # own size, and one that has not is not made to choose.
    max_tokens: Optional[int] = 0


@app.post("/chunk")
def chunk(req: ChunkRequest):
    if not req.text or not req.text.strip():
        return {"chunks": []}
    chunker = _get_chunker(req.max_tokens or 0)
    # Re-parse the markdown into a DoclingDocument so the chunker respects the
    # structure (headings/tables) instead of splitting flat text.
    fd, path = tempfile.mkstemp(suffix=".md")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(req.text)
        doc = _md_converter.convert(path).document
    finally:
        os.unlink(path)

    chunks = list(chunker.chunk(doc))
    return {
        "chunks": [
            {"text": chunker.contextualize(c), "index": i}
            for i, c in enumerate(chunks)
        ]
    }
