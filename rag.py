"""Retrieval-augmented Q&A over an indexed codebase."""

from typing import Optional

import ollama

import config

SYSTEM_PROMPT = """You are a senior software architect helping a developer understand an \
unfamiliar codebase. Answer questions using ONLY the provided code context.

Guidelines:
- Reference specific files and line numbers when you make a claim (e.g. "in app.py:42-60").
- Explain architecture, data flow, and design decisions, not just what a snippet does.
- If the provided context is insufficient to answer confidently, say so plainly and \
suggest what part of the codebase to look at next instead of guessing.
- Be precise and technical. Prefer structured explanations (short paragraphs or bullet \
points) over long unbroken prose.
"""


class CodebaseQA:
    def __init__(
        self,
        chroma_client,
        collection_name: str,
        embed_model: str = config.DEFAULT_EMBED_MODEL,
        chat_model: str = config.DEFAULT_CHAT_MODEL,
        ollama_host: str = config.OLLAMA_HOST,
    ):
        self.client = chroma_client
        self.collection = chroma_client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        self.embed_model = embed_model
        self.chat_model = chat_model
        self.ollama_client = ollama.Client(host=ollama_host)

    def retrieve(self, question: str, n_results: int = config.DEFAULT_N_RESULTS) -> list:
        resp = self.ollama_client.embeddings(model=self.embed_model, prompt=question)
        q_embedding = resp["embedding"]

        count = self.collection.count()
        if count == 0:
            return []
        n_results = min(n_results, count)

        results = self.collection.query(query_embeddings=[q_embedding], n_results=n_results)

        chunks = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            chunks.append(
                {
                    "text": doc,
                    "file": meta.get("file", "unknown"),
                    "start_line": meta.get("start_line"),
                    "end_line": meta.get("end_line"),
                    "score": round(1 - dist, 4),
                }
            )
        return chunks

    @staticmethod
    def build_context(chunks: list) -> str:
        parts = []
        for c in chunks:
            header = f"### {c['file']} (lines {c['start_line']}-{c['end_line']})"
            parts.append(f"{header}\n```\n{c['text']}\n```")
        return "\n\n".join(parts)

    def ask(self, question: str, n_results: int = config.DEFAULT_N_RESULTS,
             history: Optional[list] = None):
        """Retrieve relevant chunks and stream a chat completion.

        Returns (stream_iterator, retrieved_chunks). Iterate the stream for
        incremental response text; each item has item['message']['content'].
        """
        chunks = self.retrieve(question, n_results)
        context = self.build_context(chunks) if chunks else "(no relevant code found)"

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)

        user_msg = f"Codebase context:\n\n{context}\n\nQuestion: {question}"
        messages.append({"role": "user", "content": user_msg})

        stream = self.ollama_client.chat(model=self.chat_model, messages=messages, stream=True)
        return stream, chunks
