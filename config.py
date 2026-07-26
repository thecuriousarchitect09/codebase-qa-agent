"""Central configuration for the Codebase Q&A Agent."""

import os

# --- Ollama connection ---
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# --- Default models (must be pulled in Ollama first) ---
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = "llama3.1"

# --- Storage ---
PERSIST_DIR = os.environ.get("QA_PERSIST_DIR", "./chroma_db")
REPOS_DIR = os.environ.get("QA_REPOS_DIR", "./repos")

# --- Chunking defaults (in lines of code) ---
DEFAULT_CHUNK_SIZE = 100
DEFAULT_CHUNK_OVERLAP = 15

# --- Retrieval ---
DEFAULT_N_RESULTS = 6

# --- File filtering ---
# Extensions considered "code" for indexing purposes.
CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rb", ".rs",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cs", ".php", ".swift", ".kt",
    ".kts", ".scala", ".m", ".mm", ".sql", ".sh", ".bash", ".ps1",
    ".md", ".mdx", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg",
    ".html", ".css", ".scss", ".vue", ".svelte", ".graphql", ".proto",
    "Dockerfile", "Makefile",
}

# Directories to always skip while walking a repo.
IGNORE_DIRS = {
    ".git", "node_modules", "venv", ".venv", "env", "__pycache__",
    "dist", "build", ".idea", ".vscode", "target", "vendor",
    ".next", ".cache", "coverage", ".pytest_cache", "site-packages",
    ".mypy_cache", ".tox", "egg-info",
}

# Skip files larger than this (bytes) - avoids indexing huge generated/data files.
MAX_FILE_SIZE_BYTES = 500_000
