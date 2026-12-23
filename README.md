# LLM Anatomy

**Come è fatto un modello, pezzo per pezzo.**

Una web app locale che mostra l'architettura dei modelli che hai in [Ollama](https://ollama.com): lo schema a blocchi, l'attention, i layer e la scelta di ogni parola. I testi e i modelli restano sul tuo computer.

![La scheda Architettura con qwen3:0.6b: a sinistra lo schema del modello, a destra l'interno dell'attention](img/architettura.png)

## Che cosa serve

- macOS (sviluppata e provata qui; su Linux dovrebbe funzionare, ma non è stata provata)
- Python 3.10 o successivo
- Ollama

## 1. Installa Ollama e scarica un modello

Scarica Ollama da [ollama.com/download](https://ollama.com/download) e aprilo. Poi, dal terminale:

```bash
ollama pull qwen3:0.6b
```

È il modello consigliato per iniziare: piccolo, e l'app può mostrarne tutti i calcoli. Altri da provare:

| Modello | Dimensione | Che cosa ha di interessante |
|---|---|---|
| `qwen3:0.6b` | 523 MB | Il transformer classico: il punto di partenza |
| `gemma3:1b` | 815 MB | Alterna attention a finestra e completa |
| `granite3.1-moe:1b` | 1,4 GB | A esperti (MoE): mostra quali esperti sceglie il router per ogni token |
| `llama3.2:1b` | 1,3 GB | La famiglia Llama |
| `qwen3-embedding:0.6b` | 639 MB | Embedding: trasforma un testo in un vettore |
| `tev1:0.8b` | 1,5 GB | Decisionale: sceglie fra opzioni date |

Comandi utili: `ollama list` elenca i modelli scaricati, `ollama rm nome` ne elimina uno. Il catalogo completo è su [ollama.com/library](https://ollama.com/library).

## 2. Avvia l'app

Scarica questo progetto (**Code → Download ZIP**, oppure `git clone`), apri il terminale nella sua cartella ed esegui:

```bash
bash avvia.command
```

Il primo avvio prepara l'ambiente e installa quattro librerie, quindi serve la connessione. Poi si apre la finestra dell'app; se non succede, vai su http://127.0.0.1:8420.

Dalla volta dopo basta un doppio clic su `avvia.command`. Per chiudere, premi `Ctrl+C` nel terminale.

## 3. Scegli un modello

Il menu in alto a sinistra elenca tutti i modelli di Ollama e si aggiorna da solo quando ne scarichi uno nuovo. Il gruppo dice quanto puoi vedere:

| Gruppo | Che cosa vedi |
|---|---|
| Calcoli interni visibili | Tutto, con i numeri veri: Q, K, V, ogni layer, ogni head. Llama, Qwen 2 e 3, Gemma 3, Granite a esperti, in formato GGUF |
| Solo struttura e previsioni | L'architettura e i 20 token successivi più probabili |
| Embedding e decisionali | L'architettura e una scheda per provarli |

Comincia dalla scheda **Architettura**, poi segui il percorso di un token nel menu a sinistra.

## Se qualcosa non va

| Problema | Soluzione |
|---|---|
| "Ollama non risponde" | Apri Ollama e riprova |
| "La porta 8420 è occupata" | L'app è forse già aperta. Altrimenti: `PORTA=8421 bash avvia.command` |
| Il modello è lento o la memoria non basta | Scegline uno più piccolo: con i calcoli interni servono circa 4 GB di RAM per miliardo di parametri |
| La finestra è troppo grande o piccola | `FINESTRA=1200x800 bash avvia.command` (con Google Chrome) |

## Per chi vuole leggere il codice

- `motore/trasformatore.py`: il transformer in NumPy. `Modello.avanti` è tutto il ciclo, `Modello.layer` un blocco.
- `motore/struttura.py`: ricava l'architettura dai nomi e dalle forme dei tensori.
- `server.py` e `web/`: il server locale e la pagina.

```bash
.venv/bin/python test/test_server.py
.venv/bin/python test/test_struttura.py
.venv/bin/python test/test_campionamento.py   # serve Node.js
.venv/bin/python test/test_riferimento.py     # serve torch e transformers: confronta i calcoli con Hugging Face
```

Le spiegazioni descrivono la tecnica indicata dai file del modello. Quando un passaggio è dedotto o un pezzo non viene riconosciuto, l'app lo segnala.

## Licenza

[MIT](LICENSE). I modelli scaricati con Ollama hanno ciascuno la propria licenza.
