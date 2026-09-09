# 🎥 YouTube Tutorial

Want to understand how this project works step by step?

[Video walkthrough](https://youtu.be/6sLWhmJuLAQ)

# 🧭 Codebase Q&A Agent

Index a GitHub repository (or local folder) locally, then ask natural-language
architecture questions about it — grounded in the real source code via retrieval-
augmented generation (RAG). Runs entirely on your machine using **Ollama** for
embeddings and chat, **Chroma** as the local vector store, and **Streamlit** for the UI.

## How it works

1. **Index** — the repo is cloned (or read locally), walked file by file, and each
   code/text file is split into overlapping ~100-line chunks.
2. **Embed** — every chunk is embedded with a local Ollama embedding model
   (`nomic-embed-text` by default) and stored in a persistent Chroma collection.
3. **Ask** — your question is embedded the same way, the most similar chunks are
   retrieved, and they're passed as context to a local Ollama chat model
   (`llama3.1` by default), which answers with file/line references.

Everything (code, embeddings, chat) stays on your machine — nothing is sent to
an external API.

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running (`ollama serve`)
- `git` installed and on your PATH (needed to clone GitHub repos)
- At least one embedding model and one chat model pulled:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1        # or qwen2.5-coder, codellama, mistral, etc.
```

## Setup

```bash
cd codebase-qa-agent
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

This opens the app in your browser (default: http://localhost:8501).

## Usage

1. In the sidebar, choose **GitHub URL** (e.g. `https://github.com/owner/repo`)
   or **Local path** to a folder already on disk.
2. Optionally expand **Model & chunking settings** to pick which Ollama models
   to use, and tune chunk size/overlap and how many chunks are retrieved per question.
3. Click **Index repository**. A progress bar shows each file as it's embedded.
4. Once indexing finishes, ask questions in the chat box, for example:
   - "What's the overall architecture of this project?"
   - "How does authentication flow through the app?"
   - "Where is the database schema defined, and how is it migrated?"
   - "What design pattern does the `PaymentService` class follow?"
5. Each answer includes an expandable **Sources** panel showing the exact files,
   line ranges, and relevance scores used to generate the response.

## Project structure

```
codebase-qa-agent/
├── app.py          # Streamlit UI: indexing controls + chat interface
├── indexer.py       # Clones repos, chunks files, embeds & stores in Chroma
├── chunker.py       # Repo file walking + overlapping line-based chunking
├── rag.py           # Retrieval + prompt construction + Ollama chat streaming
├── config.py         # Defaults: models, chunk size, ignored dirs/extensions
├── requirements.txt
└── chroma_db/        # (generated) persistent vector store
└── repos/            # (generated) cloned GitHub repos
```

## Notes & tuning tips

- **Larger chunk size** (150–300 lines) gives the model more surrounding context
  per chunk but retrieves fewer distinct locations; **smaller chunks** (30–60 lines)
  give more precise, localized snippets but may lose surrounding context.
- Re-indexing the same repo name clears and rebuilds its collection, so it's safe
  to re-run after pulling new commits.
- For large monorepos, indexing can take a while since every chunk requires an
  embedding call — consider narrowing `CODE_EXTENSIONS` in `config.py` first.
- Good chat model choices for code understanding: `llama3.1`, `qwen2.5-coder`,
  `codellama`, or `deepseek-coder-v2` (pull whichever fits your hardware).

## Troubleshooting

- **"Couldn't reach Ollama"** — make sure `ollama serve` is running and that
  `OLLAMA_HOST` (default `http://localhost:11434`) is reachable.
- **`git clone failed`** — check the repo URL is public (or that your git is
  configured for private repo auth), and that `git` is installed.
- **Slow indexing** — embedding is the bottleneck; try a smaller/faster embedding
  model or reduce chunk overlap.
