# model-serving

I server dei modelli locali condivisi da tutte le istanze Gramscii. Girano su questa
macchina sotto launchd; il motore (`~/progetti/gramscii`) li raggiunge via HTTP.

Questa è la **fonte di verità**: è ciò che viene eseguito.

## Server in servizio

| file | porta | modello | venv |
|---|---|---|---|
| `docling_extraction_server.py` | 8005 | estrazione PDF (docling + TableFormer) e chunking (`/chunk`) | `.venv-docling` |
| `reranker_server.py` | 8006 | `Qwen/Qwen3-Reranker-0.6B` | `.venv` |
| `embedding_server.py` | 8204 | `google/embeddinggemma-300m` | `.venv-embed` |

Gli stack dei tre venv sono incompatibili fra loro e vanno tenuti separati. I venv non
stanno in git: si ricreano dai rispettivi requirements.

I modelli di chat, vision e OCR girano su `llama-server` con i pesi in `~/models`, senza
script custom: non c'è nulla da versionare qui per loro.

## Vincolo sul chunking

`CHUNK_MAX_TOKENS = 1933`, derivato: 2048 (contesto di EmbeddingGemma) meno il prefisso
registrato più lungo, il cuscinetto BOS/EOS, e il breadcrumb che `contextualize()`
antepone **dopo** il budget del chunker. La derivazione completa sta nel commento sopra
la costante in `docling_extraction_server.py`.

Il tetto di `HybridChunker` vale sul corpo del chunk, non sul testo finale inviato
all'embedder: con titoli lunghi la differenza fa sforare il contesto, e l'embedder
tronca in silenzio.

## Workstation

`workstation/` non riguarda questa macchina: è come far girare un modello grande su una
workstation con scheda NVIDIA e poca RAM, e una chat locale per usarlo con immagini e
PDF. Nato per la macchina di Malick, vale per qualsiasi 8 GB di VRAM.

## Copia per il deploy Linux

`gramscii/launcher/model-serving/` contiene una copia dei tre server per il deploy Linux.
Una modifica fatta lì e non riportata qui non arriva in produzione.
