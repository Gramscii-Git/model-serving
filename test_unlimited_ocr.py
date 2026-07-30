"""Prova Unlimited-OCR su un PDF con i SUOI parametri nativi.

Ogni modello OCR è addestrato su un prompt e su una ricetta di preprocessing precisi:
usare quelli di un altro modello degrada il risultato e misura la parafrasi, non il
modello. Qui si applica la ricetta di baidu/Unlimited-OCR e nient'altro:

  prompt      '<image>document parsing.'   (multi-pagina: '<image>Multi page parsing.')
  base        base_size=1024, image_size=1024, crop_mode=False
  gundam      base_size=1024, image_size=640, crop_mode=True

LIMITE NOTO di questa prova: la ricetta nativa prevede `no_repeat_ngram_size=35`, che
llama-server non espone. Se l'output mostra ripetizioni cicliche la causa è questa, non
il modello: in quel caso la prova va rifatta con mlx-vlm, che usa il processor nativo.

Uso:
  .venv/bin/python test_unlimited_ocr.py --pdf ~/Desktop/ABITO/compilato.pdf \
      --url http://127.0.0.1:8902/v1 [--modo base|gundam] [--out /tmp/out.md]
"""
import argparse
import base64
import io
import json
import time
import urllib.request

PROMPT_SINGOLA = "<image>document parsing."
PROMPT_MULTI = "<image>Multi page parsing."


def _pagina_png(pdf: str, indice: int, lato: int) -> bytes:
    import fitz
    from PIL import Image
    doc = fitz.open(pdf)
    pagina = doc[indice]
    # zoom scelto perché il lato lungo cada su `lato`: è il parametro nativo del modello,
    # non una risoluzione arbitraria.
    r = pagina.rect
    zoom = lato / max(r.width, r.height)
    pix = pagina.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.size


def _chiama(url: str, png: bytes, prompt: str, max_token: int) -> tuple:
    b64 = base64.b64encode(png).decode()
    corpo = json.dumps({
        "model": "x",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "max_tokens": max_token, "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(f"{url}/chat/completions", data=corpo,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    dt = time.monotonic() - t0
    scelta = d["choices"][0]
    return scelta["message"]["content"], dt, d.get("usage", {}), scelta.get("finish_reason")


def _ripetizioni(testo: str, finestra: int = 60) -> int:
    """Quante volte una finestra di caratteri riappare identica: sintomo del
    `no_repeat_ngram_size` mancante."""
    visti, cicli = set(), 0
    for i in range(0, max(0, len(testo) - finestra), finestra):
        pezzo = testo[i:i + finestra]
        if pezzo in visti:
            cicli += 1
        visti.add(pezzo)
    return cicli


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--modo", default="base", choices=["base", "gundam"])
    p.add_argument("--pagina", type=int, default=0)
    p.add_argument("--max-token", type=int, default=8192)
    p.add_argument("--out", default="")
    a = p.parse_args()

    lato = 1024 if a.modo == "base" else 640
    png, dim = _pagina_png(a.pdf, a.pagina, lato)
    print(f"modo {a.modo} | immagine {dim[0]}x{dim[1]} ({len(png)/1024:.0f} KB) | "
          f"prompt: {PROMPT_SINGOLA!r}")

    testo, dt, uso, fine = _chiama(a.url, png, PROMPT_SINGOLA, a.max_token)
    cicli = _ripetizioni(testo)
    print(f"\ntempo: {dt:.1f}s | token generati: {uso.get('completion_tokens', '?')} | "
          f"fine: {fine}")
    print(f"caratteri: {len(testo)} | blocchi ripetuti: {cicli}"
          f"{'  <-- ripetizione ciclica, vedi LIMITE NOTO' if cicli > 3 else ''}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(testo)
        print(f"salvato: {a.out}")
    print("\n--- primi 1500 caratteri ---")
    print(testo[:1500])


if __name__ == "__main__":
    main()
