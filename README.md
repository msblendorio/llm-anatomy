# LLM Anatomy

**Come è fatto un modello, pezzo per pezzo.**

Web app locale per studiare come un modello LLM passa dal testo al token successivo: attention (Q, K, V), blocco transformer, layer, logit e sampling. Usa i modelli che hai in Ollama e non manda niente fuori dal computer.

## Avvio

```bash
./avvia.command
```

Oppure doppio clic su `avvia.command` dal Finder. Il primo avvio crea `.venv` e installa quattro librerie; poi si apre http://127.0.0.1:8420. Ollama deve essere acceso. Con Chrome si apre una finestra dedicata di 1440×900; per un'altra misura: `FINESTRA=1200x800 ./avvia.command`.

Per vedere l'interno serve un modello con architettura supportata. Quello consigliato:

```bash
ollama pull qwen3:0.6b
```

## Due motori

| | Raggi X | Ollama |
|---|---|---|
| Chi fa i conti | `motore/trasformatore.py`, in NumPy | Ollama |
| Modelli | architetture `llama`, `qwen2`, `qwen3`, `gemma3` | tutti quelli che restituiscono i logprobs |
| Prossimo token | tutto il vocabolario | i primi 20 |
| Q, K, V, layer, esperimenti | sì | no: l'API di Ollama non li espone |

Il motore a raggi X legge, senza modificarlo, il file di pesi scaricato da Ollama. Porta i numeri in float32, quindi occupa circa 4 byte per parametro: un modello da 0,6 miliardi usa 2,4 GB, uno da 4 miliardi 16 GB. Quando cambi modello, quello di prima viene tolto dalla memoria. Calcola su CPU e accetta fino a 1024 token di contesto.

## Schede

- **Architettura**: lo schema a blocchi, in stile "Attention Is All You Need", della struttura vera di qualsiasi modello di Ollama, letta dai nomi e dalle forme dei tensori e dalla sua configurazione (`motore/struttura.py`): tipo di ogni layer, esperti, layer ripetuti, parametri. Quello che non viene riconosciuto è segnalato
- I modelli di embedding e quelli decisionali non scrivono testo: hanno il loro schema d'uscita e le schede sulle previsioni sono nascoste. Con i decisionali c'è la scheda **Decisione**: un testo, una domanda, delle opzioni, e la probabilità di ciascuna. Il menu elenca tutti i modelli di Ollama e si aggiorna da solo
- **Attention Q·K·V**: matrice di ogni head e il conto completo fra due token, con i numeri veri
- **Blocco transformer**: il residuo che attraversa norm, attention e MLP; i neuroni che pesano di più; la KV cache
- **Tutti i layer**: logit lens, cioè che cosa direbbe il modello fermandosi a ogni layer
- **Prossimo token**: classifica del vocabolario, generazione, alternative di ogni token al passaggio del mouse
- **Algoritmi di sampling**: effetto di ogni filtro, 1.000 estrazioni, confronto fra algoritmi
- **Spegni pezzi**: azzera head, attention o MLP e misura l'effetto
- **Che cosa sa**: come il modello completa una frase con quello che ha imparato (la data o la parola intera, non il singolo token) e, se indichi un seguito atteso, quanto il modello se lo aspetta e in quale layer emerge
- **Efficienza**: token al secondo in lettura e in scrittura, RAM, LLM Anatomy contro Ollama sullo stesso modello, attesa della prima parola al crescere del testo, effetto della KV cache
- **Esercizi**: sette percorsi già preparati

## Da dove leggere il codice

`Modello.avanti` in `motore/trasformatore.py` è tutto il ciclo in 15 righe; `Modello.layer` è un blocco. Poi `campionamento.py`, `tokenizzatore.py` e `pesi.py`.

## Limiti da conoscere

- La logit lens è un'approssimazione: i vettori dei primi layer non sono fatti per essere letti così.
- "Spinge verso" è l'effetto diretto di un pezzo sui logit; ignora quello che passa dai layer successivi.
- Un peso di attention alto dice dove una head guarda, non perché.
- Nel tempo di calcolo il motore didattico è più lento di Ollama.

## Opzioni e test

`PORTA=8421 ./avvia.command` cambia porta. `LLM_ANATOMY_CACHE=0` rilegge i pesi a ogni layer: lento, ma con poca RAM.

```bash
python test/test_campionamento.py   # serve node
python test/test_server.py
python test/test_struttura.py
python test/test_riferimento.py     # serve torch e transformers
```
