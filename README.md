# LLM Anatomy

**How a model is built, piece by piece.**

A local web app that shows the architecture of the models you have in [Ollama](https://ollama.com): the block diagram, the attention, the layers and how each word is chosen. Texts and models stay on your computer. The interface is in English and Italian: switch with the button at the top right.

![The Architecture tab with qwen3:0.6b: the model diagram on the left, the inside of the attention on the right](img/architettura.png)

## What you need

- macOS (developed and tested here; it should work on Linux, but has not been tested)
- Python 3.10 or later
- Ollama

## 1. Install Ollama and download a model

Download Ollama from [ollama.com/download](https://ollama.com/download) and open it. Then, from the terminal:

```bash
ollama pull qwen3:0.6b
```

This is the recommended model to start with: it is small, and the app can show all of its computations. Others to try:

| Model | Size | What makes it interesting |
|---|---|---|
| `qwen3:0.6b` | 523 MB | The classic transformer: the starting point |
| `gemma3:1b` | 815 MB | Alternates sliding-window and full attention |
| `granite3.1-moe:1b` | 1.4 GB | Mixture of experts (MoE): shows which experts the router picks for each token |
| `llama3.2:1b` | 1.3 GB | The Llama family |
| `qwen3-embedding:0.6b` | 639 MB | Embedding: turns a text into a vector |
| `tev1:0.8b` | 1.5 GB | Decision: chooses among given options |

Useful commands: `ollama list` lists the downloaded models, `ollama rm name` deletes one. The full catalog is at [ollama.com/library](https://ollama.com/library).

## 2. Start the app

Download this project (**Code → Download ZIP**, or `git clone`), open the terminal in its folder and run:

```bash
bash avvia.command
```

The first start sets up the environment and installs four libraries, so it needs a connection. Then the app window opens; if it does not, go to http://127.0.0.1:8420.

From then on, just double-click `avvia.command`. To quit, press `Ctrl+C` in the terminal.

## 3. Choose a model

The menu at the top left lists all your Ollama models and updates by itself when you download a new one. The group tells you how much you can see:

| Group | What you see |
|---|---|
| Internal computations visible | Everything, with the real numbers: Q, K, V, every layer, every head. Llama, Qwen 2 and 3, Gemma 3, Granite MoE, in GGUF format |
| Structure and predictions only | The architecture and the 20 most likely next tokens |
| Embedding and decision | The architecture and a tab to try them out |

Start from the **Architecture** tab, then follow a token's journey in the menu on the left.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Ollama is not responding" | Open Ollama and try again |
| "Port 8420 is in use" | The app may already be open. Otherwise: `PORTA=8421 bash avvia.command` |
| The model is slow or there is not enough memory | Choose a smaller one: with internal computations you need about 4 GB of RAM per billion parameters |
| The window is too large or too small | `FINESTRA=1200x800 bash avvia.command` (with Google Chrome) |

## Reading the code

- `motore/trasformatore.py`: the transformer in NumPy. `Modello.avanti` is the whole loop, `Modello.layer` one block.
- `motore/struttura.py`: derives the architecture from the names and shapes of the tensors.
- `server.py` and `web/`: the local server and the page. Every text is written in both languages, side by side: `tx(Italian, English)`.

Names in the code are in Italian, comments in English.

```bash
.venv/bin/python test/test_server.py
.venv/bin/python test/test_struttura.py
.venv/bin/python test/test_campionamento.py   # needs Node.js
.venv/bin/python test/test_riferimento.py     # needs torch and transformers: compares the results with Hugging Face
```

The explanations describe the technique indicated by the model's files. When a step is inferred or a part is not recognized, the app says so.

## License

[MIT](LICENSE). Each model downloaded with Ollama has its own license.
