# Architecture & Code Walkthrough — Codebase Q&A Agent

This document explains how the Codebase Q&A Agent is put together: the overall
architecture, the data flow from "GitHub URL" to "answer with citations," and a
tour through each module's code.

---

## 1. High-level architecture

The system is a classic **RAG (Retrieval-Augmented Generation)** pipeline, but
running entirely on local infrastructure instead of a hosted API:

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐     ┌──────────────┐
│  GitHub URL │ --> │   Indexer    │ --> │  Chroma store  │ --> │   RAG / QA    │
│ / local path│     │ (clone+chunk │     │ (embeddings +  │     │ (retrieve +   │
│             │     │  + embed)    │     │  metadata)     │     │  chat model)  │
└─────────────┘     └──────────────┘     └───────────────┘     └──────┬───────┘
                                                                       │
                                                                       v
                                                              ┌────────────────┐
                                                              │  Streamlit UI  │
                                                              │ (chat + index  │
                                                              │  controls)     │
                                                              └────────────────┘
```

Two independent phases share the same Chroma collection:

1. **Indexing phase** (`indexer.py` + `chunker.py`) — runs once per repo (or
   whenever you re-index). Turns source files into embedded, searchable chunks.
2. **Query phase** (`rag.py`) — runs on every question. Turns your question into
   an embedding, finds the nearest chunks, and asks a chat model to answer using
   only that retrieved context.

`app.py` (Streamlit) is the thin orchestration layer that wires user input to
both phases and renders the results.

### Why this design?

- **Everything local** — Ollama serves both the embedding model and the chat
  model from your machine, so no code ever leaves your computer.
- **Grounded answers** — the chat model is instructed to answer *only* from
  retrieved chunks, and every answer surfaces its sources (file + line range),
  which makes hallucination easy to catch and answers easy to verify.
- **Cheap to re-index** — because indexing and querying are decoupled, you can
  tune retrieval (chunk count, model choice) without re-embedding the whole repo.

---

## 2. End-to-end data flow

### Indexing a repo

1. User enters a GitHub URL (or local path) in the Streamlit sidebar and clicks
   **Index repository**.
2. `CodebaseIndexer.clone_repo()` shallow-clones the repo (`git clone --depth 1`)
   into `./repos/<slug>`, or the local path is used directly.
3. `chunker.load_repo_files()` walks the directory tree, skipping build
   artifacts and dependency folders (`node_modules`, `.git`, `venv`, etc.), and
   yields `(path, file_contents)` for every recognized code/text file.
4. `chunker.chunk_file()` splits each file's content into overlapping windows of
   lines (default 100 lines, 15-line overlap), so context isn't lost at chunk
   boundaries.
5. For each chunk, `CodebaseIndexer.index_repo()` calls Ollama's embeddings
   endpoint (`nomic-embed-text` by default) and stores the resulting vector in a
   Chroma collection, along with metadata: `file`, `start_line`, `end_line`.
6. A progress callback streams status back to the Streamlit progress bar so you
   can watch files being processed in real time.

### Asking a question

1. User types a question in the chat box.
2. `CodebaseQA.retrieve()` embeds the question with the same embedding model,
   then queries Chroma for the `n` most similar chunks (cosine similarity).
3. `CodebaseQA.build_context()` formats those chunks into a single context block,
   labeled by file path and line range.
4. `CodebaseQA.ask()` assembles a message list — a system prompt instructing the
   model to act as a software architect and cite files/lines, recent chat
   history (for follow-up questions), and the user's question plus retrieved
   context — and streams a response from the Ollama chat model.
5. Streamlit renders tokens as they arrive and shows a **Sources** expander
   listing exactly which files/lines/scores were used.

---

## 3. Module-by-module walkthrough

### `config.py` — central defaults

Holds every tunable constant in one place so nothing is hardcoded deep in the
logic:

- `OLLAMA_HOST` — where to reach the local Ollama server.
- `DEFAULT_EMBED_MODEL` / `DEFAULT_CHAT_MODEL` — which Ollama models to use.
- `PERSIST_DIR` / `REPOS_DIR` — where Chroma data and cloned repos live on disk.
- `DEFAULT_CHUNK_SIZE` / `DEFAULT_CHUNK_OVERLAP` — chunking granularity.
- `CODE_EXTENSIONS` / `IGNORE_DIRS` — which files count as "code" and which
  directories to skip when walking a repo.
- `MAX_FILE_SIZE_BYTES` — safety cap so huge generated/data files don't get
  indexed and waste embedding calls.

Because the UI reads several of these as defaults for its sliders/selects, changing
a value here changes the app's out-of-the-box behavior without touching any logic.

### `chunker.py` — turning files into embeddable pieces

Two responsibilities, kept file-system-agnostic and independent of Chroma/Ollama:

- **`load_repo_files(repo_path, ...)`** — walks the tree with `os.walk`, prunes
  ignored directories in place (`dirs[:] = [...]`, which is what makes `os.walk`
  skip descending into them), filters by extension/filename, skips oversized or
  binary/undecodable files, and yields `(absolute_path, content)` pairs.
- **`chunk_file(content, chunk_size, overlap)`** — splits a file's lines into
  overlapping windows. The step size is `chunk_size - overlap`, so consecutive
  chunks share a tail/head of lines — this means a function or class that spans
  a chunk boundary is still likely to appear whole in at least one chunk. Each
  chunk records its `start_line`/`end_line` so answers can cite precise
  locations later.

This module has no side effects and no external dependencies beyond the standard
library, which makes it easy to unit-test in isolation.

### `indexer.py` — cloning, chunking, and embedding into Chroma

`CodebaseIndexer` wraps a persistent Chroma client and an Ollama client:

- **`clone_repo(github_url, dest_dir)`** — wipes any previous clone at
  `dest_dir` and shallow-clones fresh via `subprocess.run(["git", "clone", ...])`,
  raising a clear error if git fails (e.g. bad URL, no network).
- **`get_or_create_collection(name)`** — one Chroma collection per repo, keyed by
  a slugified name, configured for cosine-similarity search
  (`metadata={"hnsw:space": "cosine"}`).
- **`index_repo(repo_path, collection_name, ...)`** — the main entry point:
  1. Clears any existing vectors for that collection (so re-indexing is
     idempotent rather than appending duplicates).
  2. Iterates every file from `load_repo_files`, chunks it, embeds each chunk
     via `ollama_client.embeddings(...)`, and adds it to Chroma with an id like
     `"<collection>_doc_<n>"` plus file/line metadata.
  3. Calls `progress_callback(done, total, current_file)` after each file so the
     UI can render live progress.
  4. Returns the collection plus counts of chunks and files processed, which the
     UI displays as a summary badge.

Embedding failures for a single chunk are caught and skipped rather than
aborting the whole run — a transient Ollama hiccup on one chunk shouldn't lose
the rest of the index.

### `rag.py` — retrieval + grounded chat

`CodebaseQA` is the query-time counterpart to the indexer:

- **`SYSTEM_PROMPT`** — instructs the model to answer only from provided
  context, cite files/lines, explain architecture rather than just restating
  code, and admit when context is insufficient instead of guessing.
- **`retrieve(question, n_results)`** — embeds the question with the same
  embedding model used at index time (critical: query and document embeddings
  must come from the same model to be comparable), then runs a Chroma
  similarity query. Converts Chroma's `distance` (lower = more similar) into a
  more intuitive `score = 1 - distance` for display.
- **`build_context(chunks)`** — renders each chunk as a labeled Markdown code
  block (`### file.py (lines 10-40)` followed by a fenced snippet) so the model
  sees clear boundaries between sources.
- **`ask(question, n_results, history)`** — assembles the full message list
  (system prompt → prior turns → user question + context) and calls
  `ollama_client.chat(..., stream=True)`, returning the stream generator
  alongside the retrieved chunks so the UI can render tokens incrementally and
  show sources once the stream finishes.

### `app.py` — Streamlit UI and orchestration

Ties everything together with Streamlit's session state so indexing survives
across reruns (Streamlit reruns the whole script on every interaction):

- **Sidebar** — source selection (GitHub URL vs local path), an expander for
  model/chunking settings (populated dynamically from `ollama.list()` so you
  only see models you've actually pulled), and the **Index repository** /
  **Clear index & chat** buttons.
- **Indexing handler** — on click, builds a `CodebaseIndexer`, clones or
  validates the local path, and calls `index_repo` with a callback wired to a
  Streamlit `status`/`progress` widget. Results (the `CodebaseQA` instance,
  chunk/file counts, repo label) are stashed in `st.session_state` so later
  reruns (like sending a chat message) don't need to re-index.
- **Chat loop** — renders prior messages from `st.session_state.messages`
  (including their `sources`, if any, in a collapsible expander), then on new
  input calls `CodebaseQA.ask()`, streams tokens into a placeholder with a
  blinking cursor (`▌`) for a "live typing" feel, and finally appends the
  completed message (with sources) back into session state.

Error handling is deliberately visible rather than silent: clone failures,
missing local paths, and chat/embedding errors are surfaced directly in the UI
with the underlying exception message (and a traceback in the sidebar for
indexing errors) so you can diagnose Ollama connectivity or model issues
quickly.

---

## 4. Key design decisions & trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Line-based chunking (not AST/function-based) | Language-agnostic; works the same for Python, JS, YAML, Markdown, etc. | Occasionally splits mid-function; overlap mitigates but doesn't eliminate this |
| One Chroma collection per repo | Clean separation, easy to re-index or delete a single repo | Switching repos means switching collections, not merging knowledge across repos |
| Shallow git clone (`--depth 1`) | Fast, avoids pulling entire history for large repos | No access to commit history/blame — this is a snapshot Q&A tool, not a history tool |
| Same model for index-time and query-time embeddings | Embedding spaces aren't comparable across different models | You must re-index if you switch embedding models |
| Streaming chat responses | Better perceived latency, matches chat-app UX expectations | Slightly more complex client code (iterating a generator vs. a single response) |
| Skip-on-failure for individual chunk embeddings | One bad chunk shouldn't abort indexing an entire repo | Silent partial gaps in coverage if many chunks fail (e.g. Ollama down mid-run) |

---

## 5. Extension points

If you want to build on this, the natural seams are:

- **Smarter chunking** — swap `chunker.chunk_file` for an AST-aware splitter
  (e.g. per-function/class) for languages where that matters most (Python, JS).
- **Reranking** — add a cross-encoder reranking step in `CodebaseQA.retrieve()`
  before truncating to `n_results`, to improve precision on large repos.
- **Multi-repo Q&A** — query across several Chroma collections at once and
  merge/sort results by score before building context.
- **Persistent chat history** — currently chat history lives only in
  `st.session_state` (lost on refresh); swap in a small SQLite table if you want
  it to survive restarts.
