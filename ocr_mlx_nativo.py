"""Unlimited-OCR su MLX con il controllo anti-ripetizione che il CLI non espone.

Senza freno il modello degenera: emette `<|det|>image [...]<|/det|>` all'infinito finché
non esaurisce max_tokens. Succede identico su llama.cpp e su MLX, quindi non è un difetto
di conversione: la ricetta nativa prevede `no_repeat_ngram_size=35` e nessuno dei due
percorsi lo applica.

MLX non ha `no_repeat_ngram_size`. Ha `repetition_penalty` su una finestra di contesto,
che è un'approssimazione: penalizza i token già visti invece di vietare la ripetizione di
n-grammi esatti. Va dichiarato quando si citano i risultati.

Usa solo API pubbliche di mlx-vlm e mlx-lm: nessuna modifica al modello, nessun codice
di terzi.

Uso:
  .venv/bin/python ocr_mlx_nativo.py --modello ~/models/.../unlimited-ocr-mlx \
      --immagine /tmp/pag.png [--penalita 1.15] [--finestra 256] [--max-token 4096]
"""
import argparse
import time

MODELLO_PROMPT = "document parsing."   # il template aggiunge <image> da sé


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modello", required=True)
    p.add_argument("--immagine", required=True)
    p.add_argument("--prompt", default=MODELLO_PROMPT)
    p.add_argument("--penalita", type=float, default=1.15)
    p.add_argument("--finestra", type=int, default=256, help="token guardati indietro")
    p.add_argument("--max-token", type=int, default=4096)
    p.add_argument("--out", default="")
    a = p.parse_args()

    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from mlx_vlm import load
    from mlx_vlm.generate import stream_generate

    modello, processore = load(a.modello)
    config = getattr(modello, "config", None)
    formatta = getattr(processore, "apply_chat_template", None)
    testo = a.prompt
    if formatta is not None:
        try:
            testo = formatta([{"role": "user", "content": f"<image>{a.prompt}"}],
                             add_generation_prompt=True, tokenize=False)
        except Exception:      # noqa: BLE001  template assente: si usa il prompt grezzo
            testo = a.prompt

    processori = make_logits_processors(repetition_penalty=a.penalita,
                                        repetition_context_size=a.finestra)
    campionatore = make_sampler(temp=0.0)

    t0 = time.monotonic()
    pezzi, n = [], 0
    for risposta in stream_generate(modello, processore, testo, image=[a.immagine],
                                    max_tokens=a.max_token, sampler=campionatore,
                                    logits_processors=processori):
        pezzi.append(risposta.text)
        n += 1
    fuori = "".join(pezzi)
    dt = time.monotonic() - t0

    print(f"\npenalità {a.penalita} su finestra {a.finestra} | {dt:.1f}s | "
          f"{n} token | {len(fuori)} caratteri | {len(fuori)/max(n,1):.2f} car/token")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(fuori)
        print(f"salvato: {a.out}")
    print("--- primi 1200 caratteri ---")
    print(fuori[:1200])


if __name__ == "__main__":
    main()
