"""
Knowledge Base Ingestion Script
================================
Loads data/esi_guidelines.txt, chunks it into overlapping text segments,
embeds each chunk, and persists the result to a local Chroma vector store.

Embedding providers
───────────────────
  huggingface (default) — sentence-transformers/all-MiniLM-L6-v2
      Free, runs locally, no API key required.
      pip install sentence-transformers

  openai                — text-embedding-3-small
      Requires OPENAI_API_KEY in .env.
      pip install langchain-openai

Set EMBEDDING_PROVIDER=openai in .env to use OpenAI.

Usage
─────
  python ingest_knowledge.py
  python ingest_knowledge.py --data-file data/esi_guidelines.txt --db-dir ./chroma_db
  python ingest_knowledge.py --dry-run      # parse only, no embedding
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

load_dotenv()

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

DEFAULT_DATA_FILE = "data/esi_guidelines.txt"
DEFAULT_DB_DIR    = "./chroma_db"
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 60
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()


# ─────────────────────────────────────────────
# Embedding factory
# ─────────────────────────────────────────────

def _get_embeddings():
    if EMBEDDING_PROVIDER == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError:
            print("ERROR: langchain-openai is not installed. Run: pip install langchain-openai")
            sys.exit(1)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: OPENAI_API_KEY not set in .env.")
            sys.exit(1)
        print("  Embedding provider: OpenAI (text-embedding-3-small)")
        return OpenAIEmbeddings(model="text-embedding-3-small")

    else:  # huggingface (default)
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            try:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            except ImportError:
                print(
                    "ERROR: Required packages not installed.\n"
                    "Run: pip install langchain-huggingface sentence-transformers"
                )
                sys.exit(1)
        print("  Embedding provider: HuggingFace (all-MiniLM-L6-v2, local)")
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


# ─────────────────────────────────────────────
# Text file parser
# ─────────────────────────────────────────────

def parse_protocol_sections(raw_text: str) -> list[Document]:
    """
    Parses the structured text file into one Document per protocol section.

    Expected format (see data/esi_guidelines.txt):

        === PROTO_ID ===
        Key: Value
        Key: Value
        ---
        Content text here...

        === NEXT_PROTO_ID ===
        ...

    Metadata keys (case-insensitive, hyphens normalised to underscores):
        source, source_tier, guideline_year, title,
        emergency_indicators, contraindicated_patterns

    Lists (emergency_indicators, contraindicated_patterns) are stored as
    comma-separated strings because Chroma metadata values must be scalars.
    """
    # Split on section headers: lines like "=== PROTO_XYZ ==="
    parts = re.split(r"\n=== (.+?) ===\n", raw_text)
    # parts[0] is the file preamble; then (protocol_id, body) pairs follow
    if len(parts) < 3:
        print("WARNING: No protocol sections found. Check the file format.")
        return []

    documents: list[Document] = []
    for i in range(1, len(parts), 2):
        protocol_id = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""

        # Split header block from content on the "---" separator
        if "\n---\n" in body:
            header_block, content = body.split("\n---\n", 1)
        else:
            header_block, content = "", body

        # Parse key: value metadata
        meta: dict = {"protocol_id": protocol_id}
        for line in header_block.strip().splitlines():
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key   = key.strip().lower().replace("-", "_")
            value = value.strip()
            if key == "source_tier":
                meta[key] = int(value) if value.isdigit() else 1
            elif key == "guideline_year":
                meta[key] = int(value) if value.isdigit() else 2022
            else:
                meta[key] = value  # stored as string (lists are comma-separated)

        documents.append(
            Document(page_content=content.strip(), metadata=meta)
        )

    return documents


# ─────────────────────────────────────────────
# Ingestion pipeline
# ─────────────────────────────────────────────

def ingest(data_file: str, db_dir: str, dry_run: bool = False) -> None:
    data_path = Path(data_file)
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path.resolve()}")
        sys.exit(1)

    print(f"\n{'='*55}")
    print("  Knowledge Base Ingestion")
    print(f"{'='*55}")
    print(f"  Source : {data_path.resolve()}")
    print(f"  DB dir : {Path(db_dir).resolve()}")
    print(f"  Chunks : size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")

    # ── Step 1: Load raw text ──────────────────────────────
    print("\n[1/4] Loading text file...")
    loader = TextLoader(str(data_path), encoding="utf-8")
    raw_docs = loader.load()
    raw_text = raw_docs[0].page_content
    print(f"      {len(raw_text):,} characters loaded.")

    # ── Step 2: Parse into protocol sections ──────────────
    print("[2/4] Parsing protocol sections...")
    section_docs = parse_protocol_sections(raw_text)
    if not section_docs:
        print("ERROR: No documents parsed. Aborting.")
        sys.exit(1)
    for doc in section_docs:
        print(f"      {doc.metadata.get('protocol_id', '?'):40s}  "
              f"({len(doc.page_content)} chars)")

    # ── Step 3: Chunk content ──────────────────────────────
    print(f"[3/4] Chunking with RecursiveCharacterTextSplitter "
          f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    all_chunks: list[Document] = []
    for sec_doc in section_docs:
        chunks = splitter.split_documents([sec_doc])
        # Metadata is already copied by split_documents, but ensure protocol_id
        for chunk in chunks:
            if "protocol_id" not in chunk.metadata:
                chunk.metadata["protocol_id"] = sec_doc.metadata.get("protocol_id", "UNKNOWN")
        all_chunks.extend(chunks)

    print(f"      {len(section_docs)} section(s) → {len(all_chunks)} chunk(s)")

    if dry_run:
        print("\n[DRY RUN] Skipping embedding and storage.")
        print(f"\nSample chunk (first):\n  {all_chunks[0].page_content[:200]}...")
        print(f"  Metadata: {all_chunks[0].metadata}")
        return

    # ── Step 4: Embed and persist to Chroma ───────────────
    print("[4/4] Embedding and writing to Chroma...")
    embeddings = _get_embeddings()

    # Delete existing DB so we start clean on re-ingestion
    db_path = Path(db_dir)
    if db_path.exists():
        import shutil
        shutil.rmtree(db_path)
        print(f"      Cleared existing DB at {db_dir}")

    vectorstore = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=db_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )

    count = vectorstore._collection.count()
    print(f"      Stored {count} vectors in {db_dir}")

    # ── Quick sanity check ─────────────────────────────────
    print("\n[Sanity check] Query: 'chest pain sudden onset dyspnea'")
    hits = vectorstore.similarity_search_with_score(
        "chest pain sudden onset dyspnea", k=3
    )
    for doc, dist in hits:
        sim = max(0.0, 1.0 - dist)
        pid = doc.metadata.get("protocol_id", "?")
        print(f"      similarity={sim:.3f}  protocol={pid}  "
              f"excerpt='{doc.page_content[:80]}...'")

    print(f"\n✓ Ingestion complete. Vector store ready at: {Path(db_dir).resolve()}")
    print(f"  Set EMBEDDING_PROVIDER={EMBEDDING_PROVIDER} when running the pipeline.\n")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ingest ESI guidelines into Chroma vector store.")
    p.add_argument("--data-file", default=DEFAULT_DATA_FILE,
                   help=f"Path to the source text file (default: {DEFAULT_DATA_FILE})")
    p.add_argument("--db-dir",   default=DEFAULT_DB_DIR,
                   help=f"Directory to persist the Chroma DB (default: {DEFAULT_DB_DIR})")
    p.add_argument("--dry-run",  action="store_true",
                   help="Parse and chunk only — do not embed or write to disk")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ingest(data_file=args.data_file, db_dir=args.db_dir, dry_run=args.dry_run)
