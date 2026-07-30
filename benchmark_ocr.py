import time, sys
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
import mlx.core as mx

PAGES = ["/tmp/page_0.png", "/tmp/page_1.png", "/tmp/page_2.png"]
PROMPT = ("Convert this page to Markdown. Preserve tables as markdown tables, "
          "mathematical formulas as LaTeX, headings and reading order. "
          "Output only the document content.")
MODELS = {
    "dots.ocr":     "mlx-community/dots.ocr-4bit",
    "DeepSeek-OCR": "mlx-community/DeepSeek-OCR-4bit",
    "PaddleOCR-VL": "mlx-community/PaddleOCR-VL-4bit",
}
# Content markers known to be on these scanned pages (Bettelheim units chapter, IT).
MARKERS = ["2.54", "453.6", "0.946", "celsius", "kelvin", "bilanc",
           "fahrenheit", "tabella", "conversione", "millilitr"]

def score(text):
    t = text.lower()
    hits = [m for m in MARKERS if m in t]
    return (len(text), f"{len(hits)}/{len(MARKERS)}",
            ("|" in text and "---" in text), (("frac" in text) or ("$$" in text)))

only = sys.argv[1] if len(sys.argv) > 1 else None
for name, repo in MODELS.items():
    if only and only.lower() not in name.lower():
        continue
    print(f"\n{'='*54}\n{name}  ({repo})")
    try:
        t0 = time.time(); model, processor = load(repo); cfg = load_config(repo)
        load_s = time.time() - t0
        parts, total_t = [], 0.0
        for pg in PAGES:
            fp = apply_chat_template(processor, cfg, PROMPT, num_images=1)
            t1 = time.time()
            try:
                out = generate(model, processor, fp, [pg], max_tokens=6000, temperature=0.0, verbose=False)
            except TypeError:
                out = generate(model, processor, fp, image=[pg], max_tokens=6000, verbose=False)
            total_t += time.time() - t1
            parts.append(out.text if hasattr(out, "text") else str(out))
        full = "\n\n".join(parts)
        chars, markers, md_table, formula = score(full)
        print(f"  load={load_s:.1f}s | 3 pagine={total_t:.1f}s ({total_t/3:.1f}s/pag)")
        print(f"  chars={chars} | markers contenuto={markers} | tabella_md={md_table} | formula={formula}")
        print(f"  head: {full[:220]!r}")
        open(f"/tmp/bench_{name}.md", "w").write(full)
        del model, processor
        mx.clear_cache()
    except Exception as e:
        print(f"  FALLITO: {type(e).__name__}: {str(e)[:180]}")
