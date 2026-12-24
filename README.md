# LLM Anatomy

**How a model is built, piece by piece.**

A local web app that shows the architecture of the models you have in [Ollama](https://ollama.com): the block diagram, the attention, the layers and how each word is chosen. Texts and models stay on your computer. The interface is in English and Italian: switch with the button at the top right.

![The architecture of Mistral 5 Nano drawn by LLM Anatomy: its 40 blocks, the path of a token, and the inside of linear attention and of the experts](img/architecture.png)

## What you need

- macOS, Windows or Linux
- Python 3.10 or later
- Ollama

## 1. Install Ollama and download a model

Download Ollama from [ollama.com/download](https://ollama.com/download) and open it. If you have no models yet, the app offers to download one with a click. Or, from the terminal:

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

GGUF models from [Hugging Face](https://huggingface.co/models?library=gguf) work too, once downloaded through Ollama. For example:

```bash
ollama pull hf.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
```

Useful commands: `ollama list` lists the downloaded models, `ollama rm name` deletes one. The full catalog is at [ollama.com/library](https://ollama.com/library).

## 2. Start the app

Download this project (**Code → Download ZIP**, or `git clone`), then start it from its folder:

- **macOS and Linux**: in the terminal, `bash start.command`
- **Windows**: double-click `start.bat`

The first start sets up the environment and installs four libraries, so it needs a connection. Then the app window opens; if it does not, go to http://127.0.0.1:8420.

From then on, on macOS too a double-click on `start.command` is enough. To quit, press `Ctrl+C` in the terminal.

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
| "Ollama is not responding" | Open Ollama: at startup the page then moves on by itself, otherwise try again |
| `http: no Location header in response` while downloading from Hugging Face | An error between Ollama and that repository: try the same model from another one |
| On Linux, "the weights are not in a GGUF file" for every model | Ollama runs as a service and keeps its models elsewhere: `OLLAMA_MODELS=/usr/share/ollama/.ollama/models bash start.command` |
| "Port 8420 is in use" | The app may already be open. Otherwise: `PORT=8421 bash start.command`; on Windows, in the Command Prompt: `set PORT=8421 && start.bat` |
| The model is slow or there is not enough memory | Choose a smaller one: with internal computations you need about 4 GB of RAM per billion parameters |
| The window is too large or too small | `WINDOW=1200x800 bash start.command` (macOS with Google Chrome) |

## Reading the code

- `engine/transformer.py`: the transformer in NumPy. `Model.forward` is the whole loop, `Model.layer` one block.
- `engine/structure.py`: derives the architecture from the names and shapes of the tensors.
- `server.py` and `web/`: the local server and the page. Every text is written in both languages, side by side: `tx(Italian, English)`.

```bash
.venv/bin/python test/test_server.py
.venv/bin/python test/test_structure.py
.venv/bin/python test/test_sampling.py    # needs Node.js
.venv/bin/python test/test_reference.py   # needs torch and transformers: compares the results with Hugging Face
```

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

The explanations describe the technique indicated by the model's files. When a step is inferred or a part is not recognized, the app says so.

## License

[MIT](LICENSE). Each model downloaded with Ollama has its own license.
