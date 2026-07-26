"""Streamlit app: index a GitHub repo (or local folder) and ask architecture questions."""

import os
import re
import traceback

import ollama
import streamlit as st

import config
from indexer import CodebaseIndexer
from rag import CodebaseQA

st.set_page_config(page_title="Codebase Q&A Agent", page_icon="🧭", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())
    return text.strip("_").lower() or "repo"


def get_available_models():
    """Return (embed_models, chat_models) discovered from the local Ollama server."""
    try:
        models = ollama.list().get("models", [])
        names = [m.get("model") or m.get("name") for m in models]
        embed_candidates = [n for n in names if "embed" in n.lower()]
        chat_candidates = [n for n in names if "embed" not in n.lower()]
        return embed_candidates or names, chat_candidates or names
    except Exception:
        return [], []


def render_sources(sources):
    """Render sources as a small, unobtrusive popover instead of an always-visible block."""
    if not sources:
        return
    with st.popover(f"🔗 {len(sources)} source{'s' if len(sources) != 1 else ''}"):
        for s in sources:
            st.markdown(
                f"**{s['file']}** · lines {s['start_line']}-{s['end_line']} "
                f"· relevance {s['score']}"
            )
            st.code(s["text"][:500], language=None)
            st.divider()


def init_state():
    defaults = {
        "indexer": None,
        "qa": None,
        "indexed": False,
        "repo_label": None,
        "messages": [],  # [{"role": "user"/"assistant", "content": str, "sources": list}]
        "num_chunks": 0,
        "num_files": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()

# --------------------------------------------------------------------------- #
# Sidebar: repo source + indexing controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("📦 Repository")

    embed_models, chat_models = get_available_models()
    ollama_reachable = bool(embed_models or chat_models)
    if not ollama_reachable:
        st.warning(
            "Couldn't reach Ollama or no models are pulled yet.\n\n"
            "Start it with `ollama serve` and pull models, e.g.:\n"
            "```\nollama pull nomic-embed-text\nollama pull llama3.1\n```"
        )

    source_type = st.radio("Source", ["GitHub URL", "Local path"], horizontal=True)
    if source_type == "GitHub URL":
        repo_input = st.text_input("Repo URL", placeholder="https://github.com/owner/repo")
    else:
        repo_input = st.text_input("Local folder path", placeholder="/path/to/project")

    with st.expander("⚙️ Model & chunking settings", expanded=False):
        embed_model = st.selectbox(
            "Embedding model",
            options=embed_models or [config.DEFAULT_EMBED_MODEL],
            index=0,
        )
        chat_model = st.selectbox(
            "Chat model",
            options=chat_models or [config.DEFAULT_CHAT_MODEL],
            index=0,
        )
        chunk_size = st.slider("Chunk size (lines)", 30, 300, config.DEFAULT_CHUNK_SIZE, 10)
        overlap = st.slider("Chunk overlap (lines)", 0, 100, config.DEFAULT_CHUNK_OVERLAP, 5)
        n_results = st.slider("Chunks retrieved per question", 2, 15, config.DEFAULT_N_RESULTS)

    index_clicked = st.button("🔨 Index repository", type="primary", use_container_width=True,
                               disabled=not repo_input)

    if st.session_state.indexed:
        st.success(
            f"Indexed **{st.session_state.repo_label}**\n\n"
            f"{st.session_state.num_files} files · {st.session_state.num_chunks} chunks"
        )
        if st.button("🗑️ Clear index & chat", use_container_width=True):
            st.session_state.indexer = None
            st.session_state.qa = None
            st.session_state.indexed = False
            st.session_state.repo_label = None
            st.session_state.messages = []
            st.session_state.num_chunks = 0
            st.session_state.num_files = 0
            st.rerun()

# --------------------------------------------------------------------------- #
# Handle indexing
# --------------------------------------------------------------------------- #
if index_clicked and repo_input:
    try:
        indexer = CodebaseIndexer(embed_model=embed_model)
        collection_name = slugify(repo_input.split("/")[-1] or repo_input)

        if source_type == "GitHub URL":
            dest = os.path.join(config.REPOS_DIR, collection_name)
            status = st.sidebar.status(f"Cloning {repo_input} ...", expanded=True)
            repo_path = indexer.clone_repo(repo_input, dest)
            status.update(label="Clone complete. Indexing files...", state="running")
        else:
            if not os.path.isdir(repo_input):
                st.sidebar.error(f"Local path not found: {repo_input}")
                st.stop()
            repo_path = repo_input
            status = st.sidebar.status("Indexing files...", expanded=True)

        progress_bar = status.progress(0.0)

        def on_progress(done, total, current_file):
            frac = done / total if total else 1.0
            progress_bar.progress(frac, text=f"{done}/{total}: {current_file}")

        collection, num_chunks, num_files = indexer.index_repo(
            repo_path,
            collection_name,
            chunk_size=chunk_size,
            overlap=overlap,
            progress_callback=on_progress,
        )
        status.update(label="Indexing complete!", state="complete")

        st.session_state.indexer = indexer
        st.session_state.qa = CodebaseQA(
            indexer.client, collection_name, embed_model=embed_model, chat_model=chat_model
        )
        st.session_state.indexed = True
        st.session_state.repo_label = repo_input
        st.session_state.num_chunks = num_chunks
        st.session_state.num_files = num_files
        st.session_state.messages = []
        st.rerun()

    except Exception as e:
        st.sidebar.error(f"Indexing failed: {e}")
        st.sidebar.code(traceback.format_exc())

# --------------------------------------------------------------------------- #
# Main: chat interface
# --------------------------------------------------------------------------- #
st.title("🧭 Codebase Q&A Agent")
st.caption("Index a GitHub repo (or local folder) with Ollama embeddings, then ask "
           "architecture questions grounded in the actual source.")

if not st.session_state.indexed:
    st.info("👈 Enter a GitHub URL or local folder path in the sidebar and click "
            "**Index repository** to get started.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            render_sources(msg.get("sources"))

    question = st.chat_input("Ask about the architecture, e.g. "
                              "'How does authentication flow through this app?'")
    if question:
        st.session_state.messages.append({"role": "user", "content": question, "sources": None})
        with st.chat_message("user"):
            st.markdown(question)

        # Build short chat history (exclude sources) for conversational context.
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
            if m["role"] in ("user", "assistant")
        ][-6:]

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            try:
                stream, sources = st.session_state.qa.ask(question, n_results=n_results,
                                                            history=history)
                for chunk in stream:
                    token = chunk.get("message", {}).get("content", "")
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
                render_sources(sources)
            except Exception as e:
                full_response = f"⚠️ Error while querying the model: {e}"
                placeholder.markdown(full_response)
                sources = []

        st.session_state.messages.append(
            {"role": "assistant", "content": full_response, "sources": sources}
        )
