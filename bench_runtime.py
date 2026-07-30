"""Confronta MLX e llama.cpp sullo stesso modello: latenza al primo token e velocità di
generazione, via API OpenAI-compatibile (quella che il motore usa davvero).

Perché via API e non con le librerie: è il percorso che percorrono le richieste in
produzione, quindi include il costo del server, del template di chat e dello streaming.
Misurare le librerie darebbe numeri più belli e meno veri.

Due prompt separano i due regimi che contano:
- corto  → domina la latenza fissa del server
- lungo  → domina il prefill, cioè la lettura del contesto (dove MLX è dato per forte)

La prima ripetizione è scartata: serve a scaldare la cache, e includerla misurerebbe il
caricamento invece della generazione.

Uso:
  .venv/bin/python bench_runtime.py --nome E2B --url-a http://127.0.0.1:8015/v1 \
      --url-b http://127.0.0.1:8901/v1 [--ripetizioni 3] [--token 128]
"""
import argparse
import json
import statistics as st
import time
import urllib.request

_CORTO = "Rispondi in una frase: cos'è un vettore di embedding?"
# ~1800 token: abbastanza da rendere il prefill la voce dominante.
_LUNGO = ("Di seguito un estratto di documentazione tecnica.\n\n"
          + ("Il sistema indicizza documenti in uno spazio vettoriale a 768 dimensioni. "
             "Ogni frammento viene convertito in un vettore denso tramite un modello di "
             "embedding, e la ricerca avviene per similarità del coseno. I capitoli "
             "raggruppano frammenti affini e riducono lo spazio di ricerca. ") * 90
          + "\n\nRiassumi il testo in una frase.")


def _chiama(url: str, modello: str, prompt: str, token: int) -> tuple:
    """Ritorna (secondi al primo token, token generati, secondi totali)."""
    corpo = json.dumps({
        "model": modello, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": token, "temperature": 0.0, "stream": True,
    }).encode()
    req = urllib.request.Request(f"{url}/chat/completions", data=corpo,
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    primo = None
    n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for riga in r:
            if not riga.startswith(b"data: "):
                continue
            dato = riga[6:].strip()
            if dato == b"[DONE]":
                break
            try:
                delta = json.loads(dato)["choices"][0].get("delta", {})
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            # `reasoning` conta come lavoro svolto: è tempo speso a generare token.
            if delta.get("content") or delta.get("reasoning"):
                if primo is None:
                    primo = time.monotonic() - t0
                n += 1
    return primo or 0.0, n, time.monotonic() - t0


def _misura(url: str, modello: str, prompt: str, token: int, ripetizioni: int) -> dict:
    ttft, tps = [], []
    for i in range(ripetizioni + 1):
        p, n, tot = _chiama(url, modello, prompt, token)
        if i == 0:              # scarto: scalda cache e allocazioni
            continue
        ttft.append(p)
        if tot > p and n > 1:
            tps.append((n - 1) / (tot - p))
    return {"ttft": st.median(ttft), "tps": st.median(tps) if tps else 0.0}


def _riga(etichetta: str, a: dict, b: dict) -> str:
    d_ttft = (a["ttft"] / b["ttft"] - 1) * 100 if b["ttft"] else 0
    d_tps = (b["tps"] / a["tps"] - 1) * 100 if a["tps"] else 0
    return (f"{etichetta:>10} {a['ttft']*1000:>9.0f} {b['ttft']*1000:>9.0f} {d_ttft:>+8.0f}% "
            f"{a['tps']:>9.1f} {b['tps']:>9.1f} {d_tps:>+8.0f}%")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nome", required=True)
    p.add_argument("--url-a", required=True, help="llama.cpp")
    p.add_argument("--url-b", required=True, help="MLX")
    p.add_argument("--modello-a", default="x")
    p.add_argument("--modello-b", default="x")
    p.add_argument("--ripetizioni", type=int, default=3)
    p.add_argument("--token", type=int, default=128)
    a = p.parse_args()

    print(f"\n=== {a.nome} | {a.ripetizioni} ripetizioni, {a.token} token, mediana ===")
    print(f"{'prompt':>10} {'TTFT gguf':>9} {'TTFT mlx':>9} {'delta':>9} "
          f"{'t/s gguf':>9} {'t/s mlx':>9} {'delta':>9}")
    for etichetta, prompt in (("corto", _CORTO), ("lungo", _LUNGO)):
        ra = _misura(a.url_a, a.modello_a, prompt, a.token, a.ripetizioni)
        rb = _misura(a.url_b, a.modello_b, prompt, a.token, a.ripetizioni)
        print(_riga(etichetta, ra, rb))
    print("delta positivo = MLX meglio (TTFT più basso, token/s più alti)")


if __name__ == "__main__":
    main()
