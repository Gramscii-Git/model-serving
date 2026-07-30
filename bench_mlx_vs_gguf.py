"""Confronta MLX e llama.cpp sui modelli dello stack, con le metriche native di entrambi.

Perché le metriche native e non un cronometro esterno: llama-server espone `timings` nella
risposta e mlx_vlm stampa prompt/generation tokens-per-sec. Sono le stesse due grandezze
misurate dentro i due runtime, quindi il confronto esclude HTTP, streaming e client, che
sarebbero rumore identico per entrambi e non differenza fra i runtime.

TRAPPOLA CHE HA GIÀ FALSATO UNA CORSA (2026-07-27): llama-server ha la cache dei prompt.
Ripetendo la stessa domanda processa 1 token invece di 1543 e riporta un `prompt_per_second`
che non è il prefill ma la latenza fissa: il confronto dava MLX +4214% invece del vero +178%.
Rimedi, entrambi necessari:
- ogni ripetizione porta un prefisso univoco, così la cache non può mai colpire;
- `prompt_n` viene verificato e una corsa che ha usato la cache FALLISCE, non si aggiusta.

«4 bit» non vuol dire la stessa cosa nei due formati: Q4_K_XL è dinamica e calibrata, molte
conversioni MLX sono uniformi. Per questo ogni riga dichiara la dimensione su disco, che su
Apple Silicon è il vero predittore della velocità di generazione (banda di memoria).

Uso:
  .venv/bin/python bench_mlx_vs_gguf.py [--ripetizioni 3] [--token 128] [--solo E2B]
"""
import argparse
import json
import re
import statistics as st
import subprocess
import urllib.request
from pathlib import Path

PY = "/Users/robertomarras/progetti/model-serving/.venv/bin/python"
CAND = Path.home() / "models/mlx-candidati"

# etichetta -> (url llama.cpp, gguf su disco, [candidati MLX])
STACK = {
    "E2B": ("http://127.0.0.1:8015/v1",
            Path.home() / "models/gemma-e2b/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
            [Path.home() / "models/gemma-4-e2b-it-4bit",
             CAND / "unsloth_gemma-4-E2B-it-UD-MLX-4bit",
             CAND / "OsaurusAI_gemma-4-E2B-it-qat-MXFP4"]),
    "E4B": ("http://127.0.0.1:8012/v1",
            Path.home() / "models/gemma-e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
            [CAND / "lmstudio-community_gemma-4-E4B-it-MLX-4bit",
             CAND / "mlx-community_gemma-4-e4b-it-qat-OptiQ-4bit"]),
}

CORTO = "Cos'è un vettore di embedding? Rispondi in una frase."
LUNGO = ("Di seguito un estratto di documentazione tecnica.\n\n"
         + ("Il sistema indicizza documenti in uno spazio vettoriale a 768 dimensioni. "
            "Ogni frammento viene convertito in un vettore denso tramite un modello di "
            "embedding, e la ricerca avviene per similarità del coseno. I capitoli "
            "raggruppano frammenti affini e riducono lo spazio di ricerca. ") * 90
         + "\n\nRiassumi il testo in una frase.")


class CacheColpita(RuntimeError):
    """La cache del server ha saltato il prefill: la misura non vale."""


def _peso(p: Path) -> str:
    if p.is_file():
        return f"{p.stat().st_size / 2**30:.1f}GB"
    if p.is_dir():
        n = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return f"{n / 2**30:.1f}GB" if n else "vuoto"
    return "assente"


def _gguf(url: str, prompt: str, token: int) -> tuple:
    corpo = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": token, "temperature": 0.0}).encode()
    req = urllib.request.Request(f"{url}/chat/completions", data=corpo,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        t = (json.loads(r.read()).get("timings") or {})
    n = t.get("prompt_n", 0)
    # 8 token: soglia larga per distinguere «ha rifatto il prefill» da «ne ha saltato
    # quasi tutto». Un prompt vero qui non scende mai sotto.
    if n <= 8:
        raise CacheColpita(f"prompt_n={n}: il prefill è stato saltato")
    return t.get("prompt_per_second", 0.0), t.get("predicted_per_second", 0.0)


def _mlx(modello: Path, prompt: str, token: int) -> tuple:
    out = subprocess.run(
        [PY, "-m", "mlx_vlm", "generate", "--model", str(modello), "--prompt", prompt,
         "--max-tokens", str(token), "--temperature", "0.0"],
        capture_output=True, text=True, timeout=900)
    p = re.search(r"Prompt:\s+\d+\s+tokens,\s+([\d.]+)\s+tokens-per-sec", out.stdout)
    g = re.search(r"Generation:\s+\d+\s+tokens,\s+([\d.]+)\s+tokens-per-sec", out.stdout)
    m = re.search(r"Peak memory:\s+([\d.]+)\s+GB", out.stdout)
    if not (p and g):
        errore = (out.stderr or out.stdout).strip().splitlines()
        raise RuntimeError(errore[-1][:120] if errore else "nessuna metrica in uscita")
    return float(p.group(1)), float(g.group(1)), float(m.group(1)) if m else 0.0


def _mediane(fn, prompt: str, ripetizioni: int) -> tuple:
    """Ogni giro ha un prefisso univoco: senza, la cache dei prompt di llama-server
    rende le ripetizioni successive alla prima prive di significato."""
    valori = []
    for i in range(ripetizioni):
        valori.append(fn(f"[prova {i}] {prompt}"))
    return tuple(st.median([v[j] for v in valori]) for j in range(len(valori[0])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ripetizioni", type=int, default=3)
    ap.add_argument("--token", type=int, default=128)
    ap.add_argument("--solo", default="", help="una sola etichetta, es. E2B")
    a = ap.parse_args()

    print(f"ripetizioni {a.ripetizioni} | {a.token} token | mediana | "
          f"prompt variato a ogni giro (cache disinnescata)\n")
    for nome, (url, gguf, candidati) in STACK.items():
        if a.solo and nome != a.solo:
            continue
        print(f"### {nome}")
        try:
            pg, dg = _mediane(lambda p: _gguf(url, p, a.token), CORTO, a.ripetizioni)
            pgl, dgl = _mediane(lambda p: _gguf(url, p, a.token), LUNGO, a.ripetizioni)
        except (CacheColpita, Exception) as e:  # noqa: BLE001
            print(f"  llama.cpp ERRORE: {type(e).__name__}: {e}\n")
            continue
        print(f"  {'runtime':<44} {'peso':>7} {'pre-c':>7} {'pre-l':>7} "
              f"{'dec-c':>7} {'dec-l':>7} {'RAM':>6}")
        print(f"  {'llama.cpp ' + gguf.name[:33]:<44} {_peso(gguf):>7} {pg:>7.0f} "
              f"{pgl:>7.0f} {dg:>7.1f} {dgl:>7.1f} {'mmap':>6}")
        for c in candidati:
            try:
                pm, dm, ram = _mediane(lambda p: _mlx(c, p, a.token), CORTO, a.ripetizioni)
                pml, dml, _ = _mediane(lambda p: _mlx(c, p, a.token), LUNGO, a.ripetizioni)
            except Exception as e:  # noqa: BLE001 una conversione rotta non ferma le altre
                print(f"  {'MLX ' + c.name[:39]:<44} {_peso(c):>7}  ROTTO: {e}")
                continue
            print(f"  {'MLX ' + c.name[:39]:<44} {_peso(c):>7} {pm:>7.0f} {pml:>7.0f} "
                  f"{dm:>7.1f} {dml:>7.1f} {ram:>5.1f}G")
        print()
    print("pre = prefill, dec = generazione (token/s); -c prompt corto, -l lungo (~1500 token).")


if __name__ == "__main__":
    main()
