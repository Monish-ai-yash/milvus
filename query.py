"""
Query Script — Search embeddings in Milvus and pgvector
========================================================
Usage:
    python query.py --query "your search question here"
    python query.py --query "your search question here" --top_k 5
    python query.py --query "your search question here" --source pgvector
    python query.py --query "your search question here" --source milvus
"""

import argparse
import os

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pymilvus import connections, Collection
import psycopg
from pgvector.psycopg import register_vector

# ─────────────────────────────────────────────
# CONFIGURATION — must match main_script values
# ─────────────────────────────────────────────
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

MILVUS_HOST      = "localhost"
MILVUS_PORT      = 19530
COLLECTION_NAME  = "pdf_embeddings"
EMBEDDING_DIM    = 768          # must match what was used during insert

PG_HOST  = "localhost"
PG_PORT  = 5432
PG_DB    = "vectordb"
PG_USER  = "admin"
PG_PASS  = "admin123"
PG_TABLE = "pdf_embeddings"
# ─────────────────────────────────────────────


# ══════════════════════════════════════════════
# STEP 1 — Embed the query using Gemini
# ══════════════════════════════════════════════

def embed_query(query_text: str) -> list[float]:
    """Generate a single embedding for the search query."""
    client = genai.Client(api_key=GEMINI_API_KEY)

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query_text],
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
    )

    embedding = result.embeddings[0].values
    print(f"[Gemini] Query embedded (dim={len(embedding)})")
    return embedding


# ══════════════════════════════════════════════
# STEP 2 — Search in Milvus
# ══════════════════════════════════════════════

def search_milvus(query_vector: list[float], top_k: int = 5) -> list[dict]:
    """Search Milvus collection using cosine similarity."""
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
    collection = Collection(COLLECTION_NAME)
    collection.load()

    search_params = {
        "metric_type": "COSINE",
        "params": {"ef": 100},
    }

    results = collection.search(
        data=[query_vector],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        output_fields=["id", "page", "text"],
    )

    hits = []
    for hit in results[0]:
        hits.append({
            "id":    hit.entity.get("id"),
            "page":  hit.entity.get("page"),
            "text":  hit.entity.get("text"),
            "score": round(hit.score, 4),
        })

    return hits


# ══════════════════════════════════════════════
# STEP 3 — Search in pgvector
# ══════════════════════════════════════════════

def search_pgvector(query_vector: list[float], top_k: int = 5) -> list[dict]:
    """Search pgvector table using cosine similarity."""

    conn = psycopg.connect(
        host=PG_HOST,
        port=PG_PORT,
        dbname=PG_DB,
        user=PG_USER,
        password=PG_PASS,
        connect_timeout=10,
    )
    register_vector(conn)

    # Convert to numpy array — required by pgvector psycopg adapter
    vec = np.array(query_vector, dtype=np.float32)

    cur = conn.cursor()

    # <=> is cosine distance, so 1 - distance = cosine similarity
    cur.execute(
        f"""
        SELECT id, page, text,
               1 - (embedding <=> %s) AS score
        FROM {PG_TABLE}
        ORDER BY embedding <=> %s
        LIMIT %s;
        """,
        (vec, vec, top_k),
    )

    rows = cur.fetchall()
    cur.close()
    conn.close()

    hits = []
    for row in rows:
        hits.append({
            "id":    row[0],
            "page":  row[1],
            "text":  row[2],
            "score": round(float(row[3]), 4),
        })

    return hits


# ══════════════════════════════════════════════
# PRINT RESULTS
# ══════════════════════════════════════════════

def print_results(title: str, hits: list[dict]):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    if not hits:
        print("  No results found.")
        return
    for i, hit in enumerate(hits, start=1):
        print(f"\n  [{i}] Score : {hit['score']}")
        print(f"       Page  : {hit['page']}")
        print(f"       Text  : {hit['text'][:300]}...")
    print(f"{'='*60}\n")


# ══════════════════════════════════════════════
# COMPARE RESULTS — Milvus vs pgvector
# ══════════════════════════════════════════════

def compare_results(milvus_hits: list[dict], pg_hits: list[dict]):
    """Show side-by-side comparison of results from each."""
    print(f"\n{'='*60}")
    print("  COMPARISON — Milvus vs pgvector")
    print(f"{'='*60}")

    milvus_ids = [h["id"] for h in milvus_hits]
    pg_ids     = [h["id"] for h in pg_hits]

    matching = set(milvus_ids) & set(pg_ids)
    print(f"\n  Matching results : {len(matching)} / {len(milvus_hits)}")

    if len(matching) == len(milvus_hits):
        print("  Both databases return identical results!")
    else:
        print("  Some results differ between databases.")

    print(f"{'='*60}\n")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Query Milvus and pgvector")
    parser.add_argument("--query",  required=True, help="Search query text")
    parser.add_argument("--top_k",  type=int, default=3, help="Number of results (default: 3)")
    parser.add_argument("--source", choices=["both", "milvus", "pgvector"], default="both",
                        help="Which database to query (default: both)")
    args = parser.parse_args()

    print(f"\nQuery   : {args.query}")
    print(f"Top K   : {args.top_k}")
    print(f"Source  : {args.source}")

    # Embed the query
    query_vector = embed_query(args.query)

    milvus_hits = []
    pg_hits = []

    # Search Milvus
    if args.source in ("both", "milvus"):
        print("\n[Milvus] Searching...")
        milvus_hits = search_milvus(query_vector, args.top_k)
        print_results("MILVUS RESULTS", milvus_hits)

    # Search pgvector
    if args.source in ("both", "pgvector"):
        print("\n[pgvector] Searching...")
        pg_hits = search_pgvector(query_vector, args.top_k)
        print_results("PGVECTOR RESULTS", pg_hits)

    # Compare
    if args.source == "both":
        compare_results(milvus_hits, pg_hits)


if __name__ == "__main__":
    main()