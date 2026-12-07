"""
STEP 3 - EMBEDDINGS AND VECTOR DATABASES (Module 3, 45 minutes)
Workshop: Agentic AI for University Faculty

What we add in this step:
    1. Read Markdown documents with a Markdown parser and cut them into chunks.
    2. Convert each chunk into an embedding (a list of numbers).
    3. Store the embeddings in Qdrant and search them by meaning.

This step does not need the Gemini key. Everything runs on your laptop.

CHUNKING STRATEGY (heading-aware, then size-limited)
    We do not cut the text blindly every N characters. We follow the structure
    that the author already gave in the Markdown file:

    1. SPLIT BY HEADINGS. The Markdown parser finds every heading. All the text
       under one heading forms one "section". A chunk never crosses a heading,
       so one chunk never mixes two different topics.
    2. KEEP THE HEADING PATH. Every chunk remembers its section path, for
       example "Faculty Handbook > Leave". We use it in two ways: it is added
       to the text before embedding (so the topic helps the search), and it is
       shown as the citation (so a reader can find the passage).
    3. PACK WHOLE BLOCKS. Inside a section, we keep paragraphs, lists and
       tables whole. We join the neighbouring blocks until the chunk reaches
       CHUNK_SIZE characters. A table or list is not split in the middle.
    4. SPLIT ONLY WHEN TOO BIG. If one single block is longer than CHUNK_SIZE,
       we cut it at sentence or word boundaries. Only these cuts use an overlap
       of CHUNK_OVERLAP characters, so a sentence at the border is not lost.

    Limits of this strategy: it sizes chunks by characters, not tokens, and it
    depends on good headings. If a file has wrong heading levels, the section
    path will also look wrong. Tune CHUNK_SIZE and CHUNK_OVERLAP on your own files.

Before you run:
    pip install -r requirements.txt
    Start Qdrant (see the README for the docker command).
    Put your Markdown (.md) files in the "documents" folder.

Run:
    python src/step3_embeddings.py --check
    python src/step3_embeddings.py --index
    python src/step3_embeddings.py --search "What happens if a student misses an exam?"
"""
import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from markdown_it import MarkdownIt  # the Markdown parser

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
# Read at the time of use, so that values from the .env file are picked up
# (load_dotenv() runs inside main(), after the imports).
def qdrant_url() -> str:
    return os.getenv("QDRANT_URL", "http://localhost:6333")


def qdrant_collection() -> str:
    return os.getenv("QDRANT_COLLECTION", "university_policies")

# A small embedding model. It runs locally and turns text into 384 numbers.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

DOCUMENTS_DIR = Path("documents")
CHUNK_SIZE = 1000     # maximum characters in one chunk
CHUNK_OVERLAP = 150   # characters shared by two neighbouring chunks
TOP_K = 5             # how many passages we retrieve for a question


# ---------------------------------------------------------------------------
# PART A: PARSING AND CHUNKING
# ---------------------------------------------------------------------------
def heading_text(inline_token) -> str:
    """
    Get the plain words of a heading.

    A heading such as "## **1. What is AI?**" has bold marks inside. The parser
    gives us the pieces, and we keep only the real text (not the ** marks or
    HTML tags such as <u>).
    """
    return "".join(
        child.content for child in inline_token.children
        if child.type in ("text", "code_inline")
    ).strip()


def parse_markdown(md_path: Path) -> list[dict[str, Any]]:
    """
    Read a Markdown file and return its sections.

    The parser (markdown-it-py) converts the file into a flat list of tokens,
    such as heading, paragraph, list and table. Each block token knows which
    lines of the file it covers (token.map). We use this to copy the original
    Markdown text of each block, so tables and lists stay readable.

    Each section is a dict: {"section": "Title > Sub title", "blocks": [...]}
    """
    markdown = md_path.read_text(encoding="utf-8")
    lines = markdown.splitlines()
    # "commonmark" is the basic Markdown. We also switch on table support.
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)

    sections: list[dict[str, Any]] = []
    heading_stack: list[tuple[int, str]] = []  # (level, title) of open headings
    # Text before the first heading goes to a section named after the file.
    current = {"section": md_path.stem, "blocks": []}

    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            # A new heading closes the previous section.
            if current["blocks"]:
                sections.append(current)

            level = int(token.tag[1])             # "h2" -> 2
            title = heading_text(tokens[index + 1])  # next token holds the words
            # Remove headings of the same or lower level. Then add this one.
            # So "## B" after "## A" replaces A, and "### C" goes under B.
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if title:
                heading_stack.append((level, title))
            path = " > ".join(name for _, name in heading_stack)
            current = {"section": path or md_path.stem, "blocks": []}

        elif token.level == 0 and token.map:
            # A top-level block (paragraph, list, table, code...).
            # token.map = [first_line, last_line_exclusive] in the file.
            start, end = token.map
            block = "\n".join(lines[start:end]).strip()
            if block:
                current["blocks"].append(block)

    if current["blocks"]:
        sections.append(current)
    return sections


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Cut a long text into overlapping chunks.

    Why chunks? A model compares meaning better on a small passage than on a
    full page. Why overlap? A sentence at the border of two chunks should
    not lose its meaning, so neighbouring chunks share a few characters.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    # Replace line breaks and repeated spaces with a single space.
    text = re.sub(r"\s+", " ", text).strip()

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to end the chunk at a full stop or a space, not in the middle
        # of a word. We accept the boundary only if the chunk stays big enough.
        if end < len(text):
            boundary = max(text.rfind(". ", start, end),
                           text.rfind("; ", start, end),
                           text.rfind(" ", start, end))
            if boundary > start + int(chunk_size * 0.65):
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        # Move forward, but step back by "overlap" so chunks share some text.
        start = max(end - overlap, start + 1)
    return chunks


def chunk_section(blocks: list[str], chunk_size: int = CHUNK_SIZE,
                  overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Pack the blocks of one section into chunks (see CHUNKING STRATEGY above).

    Small blocks are joined together with a blank line between them. A block
    that is bigger than chunk_size is cut by chunk_text() with overlap.
    """
    chunks: list[str] = []
    current = ""
    for block in blocks:
        if len(block) > chunk_size:
            # Too big for one chunk: close the current chunk, then cut this one.
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(chunk_text(block, chunk_size, overlap))
        elif current and len(current) + 2 + len(block) > chunk_size:
            # The block does not fit here: start a new chunk with it.
            chunks.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        chunks.append(current)
    return chunks


def load_and_chunk_documents(directory: Path) -> list[dict[str, Any]]:
    """Read every Markdown file in a folder and return chunks with metadata."""
    md_files = sorted(directory.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(
            f"No Markdown (.md) files found in {directory.resolve()}. "
            "Create the folder and add your policy documents as .md files."
        )
    all_chunks = []
    for md_path in md_files:
        for section in parse_markdown(md_path):
            for chunk_number, chunk in enumerate(chunk_section(section["blocks"])):
                all_chunks.append({
                    "text": chunk,
                    "source": md_path.name,
                    "section": section["section"],  # used as the citation
                    "chunk": chunk_number,          # number inside the section
                })
    return all_chunks


def text_to_embed(chunk: dict[str, Any]) -> str:
    """
    The text that we convert into a vector: the section path + the chunk.

    The path gives the topic. For example, a chunk that says "30 days" is
    understood better when the vector also knows it is under "Leave".
    """
    return f"{chunk['section']}\n\n{chunk['text']}"


# ---------------------------------------------------------------------------
# PART B: EMBEDDINGS
# ---------------------------------------------------------------------------
_embedding_model = None  # loaded only when first needed


def get_embedding_model():
    """
    Load the embedding model once and re-use it.

    The first run downloads the model files from the internet. After that,
    it works offline. Loading lazily keeps simple commands (like --check) fast.
    """
    global _embedding_model
    if _embedding_model is None:
        # Imported here because this library is heavy and slow to load.
        from sentence_transformers import SentenceTransformer
        print("Loading local embedding model...", file=sys.stderr)
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Convert many texts into vectors.

    normalize_embeddings=True makes every vector have length 1. Then cosine
    similarity (the angle between two vectors) is a simple, fair measure of
    how close two meanings are.
    """
    vectors = get_embedding_model().encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Convert one search question into a vector, using the same model."""
    vector = get_embedding_model().encode(
        [text], normalize_embeddings=True, show_progress_bar=False
    )[0]
    return vector.tolist()


# ---------------------------------------------------------------------------
# PART C: QDRANT (THE VECTOR DATABASE) THROUGH ITS REST API
# ---------------------------------------------------------------------------
def qdrant_request(method: str, endpoint: str,
                   body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send one HTTP request to Qdrant and return the JSON reply."""
    response = requests.request(method, f"{qdrant_url()}{endpoint}",
                                json=body, timeout=60)
    if not response.ok:
        raise RuntimeError(f"Qdrant HTTP {response.status_code}: {response.text}")
    return response.json() if response.content else {}


def create_collection_if_needed() -> None:
    """Create the collection (like a table) if it does not exist yet."""
    check = requests.get(f"{qdrant_url()}/collections/{qdrant_collection()}", timeout=15)
    if check.status_code == 200:
        print(f"Qdrant collection '{qdrant_collection()}' already exists.")
        return
    if check.status_code != 404:
        raise RuntimeError(f"Qdrant connection error: {check.text}")

    qdrant_request("PUT", f"/collections/{qdrant_collection()}", {
        # The size must match the embedding model. Cosine is our distance.
        "vectors": {"size": EMBEDDING_DIMENSION, "distance": "Cosine"}
    })
    print(f"Created Qdrant collection '{qdrant_collection()}'.")


def stable_point_id(chunk: dict[str, Any]) -> str:
    """
    Make an ID from the chunk's content.

    The same chunk always gets the same ID. So if you run --index twice,
    the old points are overwritten and no duplicates are created.
    """
    identity = f"{chunk['source']}|{chunk['section']}|{chunk['chunk']}|{chunk['text']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def index_documents() -> None:
    """Full pipeline: parse, chunk, embed and store."""
    chunks = load_and_chunk_documents(DOCUMENTS_DIR)
    print(f"Created {len(chunks)} chunks.")

    vectors = embed_documents([text_to_embed(item) for item in chunks])
    create_collection_if_needed()

    # Upload in batches. One request per chunk would be very slow.
    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        points = [
            # The payload is the metadata stored next to each vector.
            {"id": stable_point_id(c), "vector": v, "payload": c}
            for c, v in zip(chunks[start:start + batch_size],
                            vectors[start:start + batch_size])
        ]
        qdrant_request("PUT", f"/collections/{qdrant_collection()}/points?wait=true",
                       {"points": points})
        print(f"Indexed {min(start + batch_size, len(chunks))}/{len(chunks)}")
    print("Indexing complete.")


# ---------------------------------------------------------------------------
# PART D: SEMANTIC SEARCH
# ---------------------------------------------------------------------------
def search_policy(question: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
    """
    Find the passages whose meaning is closest to the question.

    Unlike keyword search, this can match "missed exam" with a passage
    that says "absence from an examination", because the meanings are close.
    """
    result = qdrant_request("POST", f"/collections/{qdrant_collection()}/points/query", {
        "query": embed_query(question),
        "limit": top_k,
        "with_payload": True,
        # Ignore very weak matches, so unrelated text is not returned.
        "score_threshold": 0.20,
    })
    hits = result.get("result", {}).get("points", [])

    passages = []
    for rank, hit in enumerate(hits, start=1):
        payload = hit.get("payload", {})
        passages.append({
            "citation": f"[{rank}]",  # label the model will use while citing
            "text": payload.get("text", ""),
            "source": payload.get("source", "Unknown source"),
            "section": payload.get("section", "?"),
            "score": hit.get("score"),
        })
    return passages


def check_connection() -> None:
    """Confirm that Qdrant is running and show the collection details."""
    response = requests.get(f"{qdrant_url()}/", timeout=10)
    response.raise_for_status()
    print("Qdrant is reachable:", response.text[:200])
    data = qdrant_request("GET", f"/collections/{qdrant_collection()}")
    print(json.dumps(data.get("result", {}), indent=2))


# ---------------------------------------------------------------------------
# COMMAND LINE
# ---------------------------------------------------------------------------
def main() -> None:
    # Load the settings (API key, Qdrant address) from the .env file, if present.
    load_dotenv()
    parser = argparse.ArgumentParser(description="Step 3: embeddings and Qdrant")
    parser.add_argument("--check", action="store_true", help="Check Qdrant.")
    parser.add_argument("--index", action="store_true", help="Index the Markdown files.")
    parser.add_argument("--search", type=str, help="Search the indexed documents.")
    args = parser.parse_args()

    if args.check:
        check_connection()
    elif args.index:
        index_documents()
    elif args.search:
        for p in search_policy(args.search):
            print(f"{p['citation']} {p['source']}, section: {p['section']} "
                  f"(score {p['score']:.2f})\n{p['text'][:300]}...\n")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
