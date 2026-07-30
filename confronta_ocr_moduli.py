"""Confronta OCR sullo stesso modulo, ciascuno con i SUOI parametri nativi.

Non si usa il prompt di un modello sull'altro: ogni modello è addestrato su una ricetta
precisa e parafrasarla misura la parafrasi, non il modello.

  dots.mocr        prompt ufficiale `prompt_layout_all_en`, pagina a 2,5 Mpixel
  Unlimited-OCR    prompt `<image>document parsing.`, lato lungo 1024 (modalità base)

Il confronto è sui NOMI DEI CAMPI, non sul testo totale: in un modulo l'etichetta guida
l'estrazione, quindi sbagliare «Destinatari» conta più che perdere una riga di preambolo.
Le etichette attese sono lette dal PDF di riferimento, non scritte a mano.

Uso:
  .venv/bin/python confronta_ocr_moduli.py --pdf ~/Desktop/ABITO/compilato.pdf
"""
import argparse
import base64
import io
import json
import re
import time
import urllib.request

DOTS_URL = "http://127.0.0.1:8016/v1"
DOTS_PIXEL = 2_500_000
UNLIMITED_URL = "http://127.0.0.1:8902/v1"
UNLIMITED_LATO = 1024
UNLIMITED_PROMPT = "<image>document parsing."


def _dots_prompt() -> str:
    """Legge il prompt ufficiale dal sorgente del server di produzione invece di
    ricopiarlo: una copia diverge in silenzio appena qualcuno tocca l'originale.
    Si estrae dall'AST e non importando il modulo, che tira dentro le dipendenze del
    server (pypdfium2 e altre) assenti in questo ambiente."""
    import ast
    sorgente = ast.parse(open(
        "/Users/robertomarras/progetti/model-serving/docling_extraction_server.py",
        encoding="utf-8").read())
    for nodo in sorgente.body:
        if not isinstance(nodo, ast.Assign):
            continue
        if not any(getattr(t, "id", "") == "DOTS_PROMPT" for t in nodo.targets):
            continue
        v = nodo.value
        # `DOTS_PROMPT = os.getenv("DOTS_PROMPT", ("...")) `: serve il default, cioè
        # il secondo argomento della chiamata.
        if isinstance(v, ast.Call) and len(v.args) == 2:
            return ast.literal_eval(v.args[1])
        return ast.literal_eval(v)
    raise RuntimeError("DOTS_PROMPT non trovato nel sorgente del server")


def _png(pdf: str, pagina: int, *, pixel: int = 0, lato: int = 0) -> bytes:
    import fitz
    from PIL import Image
    p = fitz.open(pdf)[pagina]
    r = p.rect
    zoom = (lato / max(r.width, r.height)) if lato else 2.0
    pix = p.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if pixel and img.width * img.height > pixel:
        s = (pixel / (img.width * img.height)) ** 0.5
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.size


def _chiama(url: str, png: bytes, prompt: str, max_token: int) -> tuple:
    b64 = base64.b64encode(png).decode()
    corpo = json.dumps({"model": "x", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": prompt}]}],
        "max_tokens": max_token, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{url}/chat/completions", data=corpo,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"]["content"], time.monotonic() - t0,
            d.get("usage", {}).get("completion_tokens", 0))


def _pulisci(t: str) -> str:
    """Il path MLX restituisce BPE grezzo: Ġ è lo spazio, Ċ l'a capo."""
    return t.replace("Ġ", " ").replace("Ċ", "\n").replace("Â", "")


def _parole(t: str) -> set:
    return {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]{4,}", _pulisci(t))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", required=True)
    p.add_argument("--pagina", type=int, default=0)
    p.add_argument("--atteso", default="", help="file con le etichette vere, una per riga")
    p.add_argument("--max-token", type=int, default=8192)
    a = p.parse_args()

    png_d, dim_d = _png(a.pdf, a.pagina, pixel=DOTS_PIXEL)
    png_u, dim_u = _png(a.pdf, a.pagina, lato=UNLIMITED_LATO)
    print(f"dots.mocr    immagine {dim_d[0]}x{dim_d[1]}")
    print(f"Unlimited    immagine {dim_u[0]}x{dim_u[1]}\n")

    risultati = {}
    for nome, url, png, prompt in (
            ("dots.mocr", DOTS_URL, png_d, _dots_prompt()),
            ("Unlimited-OCR", UNLIMITED_URL, png_u, UNLIMITED_PROMPT)):
        try:
            testo, dt, tok = _chiama(url, png, prompt, a.max_token)
        except Exception as e:  # noqa: BLE001 un modello giù non deve nascondere l'altro
            print(f"{nome:<15} ERRORE: {e}")
            continue
        testo = _pulisci(testo)
        risultati[nome] = testo
        with open(f"/tmp/ocr_{nome.replace('.', '_')}.txt", "w", encoding="utf-8") as f:
            f.write(testo)
        print(f"{nome:<15} {dt:>6.1f}s | {tok:>5} token | {len(testo):>6} caratteri | "
              f"{len(testo)/max(tok,1):.2f} car/token")

    if a.atteso:
        attese = [r.strip().lower() for r in open(a.atteso, encoding="utf-8") if r.strip()]
        print(f"\netichette attese: {len(attese)}")
        for nome, testo in risultati.items():
            basso = testo.lower()
            trovate = [e for e in attese if e in basso]
            print(f"  {nome:<15} {len(trovate)}/{len(attese)} trovate letteralmente")
    elif len(risultati) == 2:
        a_set, b_set = (_parole(t) for t in risultati.values())
        nomi = list(risultati)
        print(f"\nparole (4+ lettere) trovate da entrambi: {len(a_set & b_set)}")
        print(f"  solo {nomi[0]}: {len(a_set - b_set)} | solo {nomi[1]}: {len(b_set - a_set)}")
    print("\noutput completi in /tmp/ocr_*.txt")


if __name__ == "__main__":
    main()
