"""
PDF → Gemini Embeddings (768-dim) → Milvus → pgvector Migration Pipeline
================================================================
Steps:
    1. Parse PDF using PyMuPDF
    2. Chunk text
    3. Generate embeddings using Gemini (gemini-embedding-001, 768-dim)
    4. Store in local Milvus
    5. Transfer from Milvus → pgvector (PostgreSQL)

Usage:
    python main_script.py --pdf your_file.pdf
"""

import argparse
import time
import uuid
import os

import fitz  
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)
import psycopg
from pgvector.psycopg import register_vector

# ─────────────────────────────────────────────
# CONFIGURATION  — edit these as needed
# ─────────────────────────────────────────────
load_dotenv()  # load variables from .env if present
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

MILVUS_HOST = "localhost"
MILVUS_PORT = 19530
COLLECTION_NAME = "pdf_embeddings"
EMBEDDING_DIM = 768           # Using 768-dim embeddings (smaller, faster)

PG_HOST = "localhost"
PG_PORT = 5432
PG_DB   = "vectordb"
PG_USER = "admin"
PG_PASS = "admin123"
PG_TABLE = "pdf_embeddings"

CHUNK_SIZE = 500              # characters per chunk
CHUNK_OVERLAP = 50            # overlap between chunks
BATCH_SIZE = 5                # embeddings per Gemini API call (max ~100)
# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
# STEP 1 — Parse PDF with PyMuPDF
# ══════════════════════════════════════════════

def parse_pdf(pdf_path: str) -> list[dict]:
    """Extract text page-by-page from a PDF."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page": page_num, "text": text})
    doc.close()
    print(f"[PDF] Extracted {len(pages)} pages from '{pdf_path}'")
    return pages


def chunk_text(pages: list[dict], chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[dict]:
    """Split page text into overlapping chunks."""
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append({
                    "id": str(uuid.uuid4()),
                    "page": page["page"],
                    "text": chunk,
                })
            start += chunk_size - overlap
    print(f"[Chunking] Created {len(chunks)} chunks")
    return chunks


# ══════════════════════════════════════════════
# STEP 2 — Generate Embeddings with Gemini
# ══════════════════════════════════════════════

def generate_embeddings(chunks: list[dict]) -> list[dict]:
    """Call Gemini embedding API in batches and attach vectors to chunks."""
    client = genai.Client(api_key=GEMINI_API_KEY)

    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        texts = [c["text"] for c in batch]

        print(f"[Gemini] Embedding batch {i // BATCH_SIZE + 1} "
              f"({len(texts)} chunks)...")

        result = client.models.embed_content(
            model="gemini-embedding-001",
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
        )

        for chunk, embedding in zip(batch, result.embeddings):
            chunk["embedding"] = embedding.values   # list[float]

        # Respect Gemini rate limits
        time.sleep(0.5)

    print(f"[Gemini] All embeddings generated (dim={len(chunks[0]['embedding'])})")
    return chunks


# ══════════════════════════════════════════════
# STEP 3 — Store in Milvus
# ══════════════════════════════════════════════

def setup_milvus() -> Collection:
    """Connect to Milvus and create collection if it doesn't exist."""
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    print(f"[Milvus] Connected to {MILVUS_HOST}:{MILVUS_PORT}")

    if utility.has_collection(COLLECTION_NAME):
        print(f"[Milvus] Collection '{COLLECTION_NAME}' already exists — using it")
        collection = Collection(COLLECTION_NAME)
        collection.load()
        return collection

    # Define schema
    fields = [
        FieldSchema(name="id",        dtype=DataType.VARCHAR, max_length=64, is_primary=True),
        FieldSchema(name="page",      dtype=DataType.INT64),
        FieldSchema(name="text",      dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]
    schema = CollectionSchema(fields=fields, description="PDF embeddings")
    collection = Collection(name=COLLECTION_NAME, schema=schema)

    # Create HNSW index on the embedding field
    index_params = {
        "metric_type": "COSINE",
        "index_type": "HNSW",
        "params": {"M": 16, "efConstruction": 200},
    }
    collection.create_index(field_name="embedding", index_params=index_params)
    collection.load()
    print(f"[Milvus] Collection '{COLLECTION_NAME}' created with HNSW index")
    return collection


def insert_into_milvus(collection: Collection, chunks: list[dict]):
    """Batch-insert chunks into Milvus."""
    ids        = [c["id"]        for c in chunks]
    pages      = [c["page"]      for c in chunks]
    texts      = [c["text"]      for c in chunks]
    embeddings = [c["embedding"] for c in chunks]

    collection.insert([ids, pages, texts, embeddings])
    collection.flush()
    print(f"[Milvus] Inserted {len(chunks)} records into '{COLLECTION_NAME}'")


# ══════════════════════════════════════════════
# STEP 4 — Transfer Milvus → pgvector
# ══════════════════════════════════════════════

def setup_pgvector() -> psycopg.Connection:
    """Connect to PostgreSQL and create the table + pgvector index."""
    conn = psycopg.connect(
        host=PG_HOST, port=PG_PORT,
        dbname=PG_DB, user=PG_USER, password=PG_PASS,
    )
    conn.autocommit = True
    # Enable pgvector adapters for psycopg3 so Python lists map to vector
    register_vector(conn)
    cur = conn.cursor()

    # Enable pgvector extension
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # Create table — same structure as Milvus collection
    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {PG_TABLE} (
            id        TEXT PRIMARY KEY,
            page      INTEGER,
            text      TEXT,
            embedding vector({EMBEDDING_DIM})
        );
    """)

    # Create HNSW index (mirrors Milvus HNSW index, cosine metric)
    cur.execute(f"""
        CREATE INDEX IF NOT EXISTS {PG_TABLE}_embedding_idx
        ON {PG_TABLE}
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 200);
    """)

    cur.close()
    print(f"[pgvector] Table '{PG_TABLE}' ready with HNSW index (cosine)")
    return conn


def fetch_all_from_milvus(collection: Collection) -> list[dict]:
    """Query all records from Milvus."""
    results = collection.query(
        expr="page >= 0",          # fetch everything
        output_fields=["id", "page", "text", "embedding"],
        limit=16384,               # increase if you have more records
    )
    print(f"[Milvus] Fetched {len(results)} records to transfer")
    return results


def transfer_to_pgvector(conn, records: list[dict]):
    """Insert Milvus records into pgvector table."""
    cur = conn.cursor()

    rows = [
        (r["id"], r["page"], r["text"], r["embedding"])
        for r in records
    ]

    cur.executemany(
        f"""
        INSERT INTO {PG_TABLE} (id, page, text, embedding)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (id) DO NOTHING;
        """,
        rows,
    )

    cur.close()
    print(f"[pgvector] Transferred {len(rows)} records into '{PG_TABLE}'")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="PDF → Milvus → pgvector pipeline")
    parser.add_argument("--pdf",      required=True, help="Path to input PDF file")
    parser.add_argument("--skip-milvus", action="store_true",
                        help="Skip Milvus insert; only transfer existing data to pgvector")
    args = parser.parse_args()

    if not args.skip_milvus:
        # ── Parse & Embed ──────────────────────────
        pages  = parse_pdf(args.pdf)
        chunks = chunk_text(pages)
        chunks = generate_embeddings(chunks)

        # ── Store in Milvus ────────────────────────
        collection = setup_milvus()
        insert_into_milvus(collection, chunks)
    else:
        connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
        collection = Collection(COLLECTION_NAME)
        collection.load()
        print("[Milvus] Skipped insert — using existing collection")

    # ── Transfer to pgvector ───────────────────
    records = fetch_all_from_milvus(collection)
    pg_conn = setup_pgvector()
    transfer_to_pgvector(pg_conn, records)
    pg_conn.close()

    print("\n✅ Pipeline complete!")
    print(f"   Embedding dimension  : {EMBEDDING_DIM}")
    print(f"   Milvus collection    : {COLLECTION_NAME}  @ {MILVUS_HOST}:{MILVUS_PORT}")
    print(f"   pgvector table       : {PG_TABLE}  @ {PG_HOST}:{PG_PORT}/{PG_DB}")


if __name__ == "__main__":
    main()