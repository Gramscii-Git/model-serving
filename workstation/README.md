# workstation

Far girare un modello grande su una macchina piccola, e una chat locale per usarlo.

Scritto per la workstation di Malick: **Ryzen 5 3600, RTX 2070 Super da 8 GB,
16 GB di DDR4-3600**. I numeri qui dentro valgono per quella configurazione e
sono stati verificati il 12 settembre 2026 contro l'API di Hugging Face e
l'aiuto di `llama-server`.

## Perché questo modello

`Qwen3.6-35B-A3B` ha 34,7 miliardi di parametri e ne accende **3 per token**:
8 esperti su 256. Un modello denso da 35 miliardi leggerebbe tutti i suoi pesi
a ogni token e su questa macchina non girerebbe. Questo tiene tutto in memoria
ma ne attraversa un dodicesimo per volta, ed è l'unica architettura con cui su
8 GB di scheda un modello grande resta usabile.

Legge anche immagini. L'architettura dichiarata nel GGUF è `qwen35moe`,
supportata da `llama.cpp` di serie: nessuna build speciale.

| | |
|---|---|
| parametri totali | 34,7 miliardi, tutti residenti |
| attivi per token | 3 miliardi, 8 esperti su 256 |
| contesto nativo | 262.144 token |
| licenza | Apache 2.0 |

## 1. llama.cpp con CUDA

La 2070 Super è Turing, capacità di calcolo **7.5**.

### Windows

Da [github.com/ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases),
l'ultima versione **che abbia dei file allegati** (non tutte ne hanno). Servono
due zip con lo stesso numero di build:

```
llama-bXXXXX-bin-win-cuda-12.4-x64.zip    i programmi
cudart-llama-bin-win-cuda-12.4-x64.zip    il runtime CUDA
```

Scompattali **nella stessa cartella**. Senza il secondo, il primo parte e non
vede la scheda video.

CUDA 12.4 e non 13 perché funziona anche con driver NVIDIA più vecchi. Con
driver recenti la 13.3 va uguale.

### Linux

Su Linux il sistema occupa circa 2 GB di RAM in meno, e su questa macchina
quei 2 GB sono la differenza fra una quantizzazione e quella sopra.

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release -j
```

`75` è la capacità di calcolo della Turing: compilare solo quella dimezza il
tempo di build. Serve il CUDA Toolkit installato; la guida ufficiale è
[`docs/build.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

## 2. I pesi

Repository: [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF).

Il vincolo non è la scheda video: sono i **16 GB di RAM**, perché è lì che
finiscono i pesi degli esperti, che sono l'85-90% del totale.

| file | peso | su questa macchina |
|---|---|---|
| `UD-Q2_K_XL` | 11,4 GB | sicuro ovunque, qualità più bassa |
| **`UD-IQ3_S`** | **12,7 GB** | **parti da qui**: comodo su Windows e su Linux |
| `UD-Q3_K_S` | 14,3 GB | Linux, con poco margine |
| `UD-Q3_K_M` | 15,5 GB | solo Linux, stretto |
| `UD-IQ4_XS` | 16,5 GB | solo con paginazione da SSD, rischioso |

Per la vista serve un secondo file, nello stesso repository:

| file | peso | |
|---|---|---|
| **`mmproj-F16.gguf`** | **0,84 GB** | prendi questo |
| `mmproj-BF16.gguf` | 0,84 GB | equivalente |
| `mmproj-F32.gguf` | 1,66 GB | il doppio della memoria, nessun guadagno in inferenza |

### Scaricali con aria2c

Hugging Face limita la banda **per connessione**, circa 150 KB/s ciascuna. Con
una sola connessione 12,7 GB sono quasi un giorno; con sedici sono minuti.

```bash
BASE=https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main

aria2c "$BASE/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" -x 16 -s 16 -c --file-allocation=none
aria2c "$BASE/mmproj-F16.gguf"               -x 16 -s 16 -c --file-allocation=none
```

`-x 16` apre sedici connessioni, `-s 16` spezza il file in sedici parti, `-c`
riprende se si interrompe.

## 3. Avviarlo

```bash
llama-server \
  -m Qwen3.6-35B-A3B-UD-IQ3_S.gguf \
  --mmproj mmproj-F16.gguf \
  --n-cpu-moe 999 \
  -ngl 99 \
  -c 32768 \
  -fa on \
  --jinja \
  --host 127.0.0.1 --port 8080 \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0
```

| opzione | cosa fa |
|---|---|
| `--mmproj` | carica il proiettore che trasforma un'immagine in qualcosa che il modello legge. Senza, le immagini vengono ignorate in silenzio |
| `--n-cpu-moe 999` | tiene **tutti** i pesi degli esperti nella RAM di sistema. È la configurazione sicura, non la più veloce |
| `-ngl 99` | tutto il resto, attenzione ed embedding, sulla scheda video |
| `-c 32768` | lunghezza del contesto. Il nativo è 262.144, ma la cache del contesto occupa VRAM |
| `-fa on` | flash attention. Su 8 GB non è opzionale |
| `--jinja` | usa il template di conversazione scritto dentro il modello. Senza, le risposte escono sformate |

Se la VRAM è al limite, `--no-mmproj-offload` tiene il proiettore sulla CPU e
libera 0,84 GB sulla scheda. Le immagini si leggono più lentamente ma tutto il
resto respira.

## 4. Tarare `--n-cpu-moe`

È l'unica cosa che dipende dalla macchina e non si può scrivere a priori.

| dove stanno i pesi | banda | quanto ci sta |
|---|---|---|
| VRAM della 2070 Super | 448 GB/s | 8 GB |
| RAM di sistema DDR4-3600 | circa 50 GB/s | 16 GB |

Nove volte di differenza. Il numero dopo `--n-cpu-moe` dice quanti strati di
esperti restano sulla CPU: più è basso, più ne salgono sulla scheda.

1. parti da `999` e segna i token al secondo che `llama-server` stampa a fine risposta
2. riprova con `30`, poi `24`, poi `18`, poi `12`
3. a ogni giro guarda la VRAM con `nvidia-smi` mentre genera
4. quando il server non parte più, o la VRAM è piena, sei andato uno troppo in là: risali di quattro

Lascia sempre circa **1 GB di VRAM libero**: la cache del contesto cresce
mentre la conversazione va avanti, e se la riempi il server muore a metà di
una risposta invece che all'avvio.

Dieci minuti di prove possono valere il doppio della velocità.

## 5. I parametri di campionamento

Dalla card del modello. Non sono preferenze: sono la configurazione con cui
quel modello è stato addestrato e valutato. Prenderli dalla card di un altro
modello non dà errore, dà risposte peggiori senza che si capisca perché.

| modalità | temp | top_p | top_k | min_p | presence |
|---|---|---|---|---|---|
| **ragionamento, codice** | **0.6** | 0.95 | 20 | 0.0 | 0.0 |
| ragionamento, generale | 1.0 | 0.95 | 20 | 0.0 | 1.5 |
| senza ragionamento | 0.7 | 0.80 | 20 | 0.0 | 1.5 |

## 6. La chat

`chat/index.html` è un'interfaccia locale: una barra laterale con le
conversazioni, e un'area dove si trascinano immagini e PDF.

**Va aperta da un server locale, non con un doppio clic.** Il prompt di
sistema sta in `prompts/system.md`, e un file aperto con `file://` non può
leggere un altro file accanto a sé.

```bash
cd workstation
python3 -m http.server 8000
```

Poi [http://localhost:8000/chat/](http://localhost:8000/chat/).

Cosa fa, e perché:

- **I PDF diventano immagini.** `llama.cpp` legge immagini, non PDF. La pagina
  rasterizza ogni pagina con pdf.js e la manda come immagine, **in ordine e
  con il numero di pagina**, così una tabella spezzata su due pagine arriva
  come un documento solo.
- **Le pagine larghe vengono ridotte a 1400 pixel.** Sopra quella soglia il
  codificatore visivo non guadagna niente e ogni pixel in più è contesto speso.
- **Le conversazioni stanno nel browser**, in `localStorage`. Nessun database,
  nessun server, niente che esca dalla macchina. Cancellare i dati del sito le
  cancella.
- **Il prompt di sistema è un file**, `prompts/system.md`, in inglese. Si
  modifica lì e basta ricaricare la pagina. Dice al modello chi legge, che
  risponde in italiano, e come trattare le pagine di un PDF.

Il pallino in basso a sinistra dice se il modello risponde. Se è rosso,
`llama-server` non è in ascolto: controlla con `curl http://127.0.0.1:8080/health`.

## Se ti blocchi

- [Google Antigravity](https://antigravity.google/download) — ambiente di
  sviluppo con agenti, gratuito in anteprima pubblica, Gemini 3 Pro con limiti
  generosi. Windows, macOS, Linux.
- [GitHub Student Pack](https://education.github.com/pack) — Copilot Pro
  gratuito finché sei iscritto. Verifica con la mail del Politecnico.
- [Discussioni di llama.cpp](https://github.com/ggml-org/llama.cpp/discussions)
  — dove chiedono tutti gli altri che hanno una 2070 e un modello troppo grande.

Quando chiedi, porta i numeri con te:

```
llama.cpp con CUDA su RTX 2070 Super (8 GB, Turing, compute 7.5),
Ryzen 5 3600, 16 GB di RAM, su [Windows / Linux].
Modello: Qwen3.6-35B-A3B-UD-IQ3_S.gguf, architettura qwen35moe.
Comando: [il comando intero]
Errore: [l'output intero, non un riassunto]
Cosa ho già provato: [...]
```

La riga che conta di più è la penultima. **Incolla l'errore per intero**: un
errore riassunto a parole perde esattamente il dettaglio che lo spiega, e chi
risponde, umano o modello, tira a indovinare.

## Come sai che funziona

A fine risposta `llama-server` stampa due numeri:

```
prompt eval time = ... tokens per second    quanto in fretta legge
       eval time = ... tokens per second    quanto in fretta scrive
```

Il secondo è quello che senti. Con la taratura fatta, su questa macchina
aspettati **fra 12 e 20 token al secondo**. Sotto i 5 c'è qualcosa che non va,
e quasi sempre è `--n-cpu-moe` troppo basso, che manda il sistema a paginare
su disco.
