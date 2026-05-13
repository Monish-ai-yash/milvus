import os
import sys
import platform
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

load_dotenv()

MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "my_document_collection")
MILVUS_LITE_DB = os.getenv("MILVUS_LITE_DB", "./milvus_lite.db")
MODEL_NAME = 'all-MiniLM-L6-v2'
VECTOR_DIM = 384

def _get_client():
    try:
        import milvus_lite  # noqa: F401
        print(f"Using Milvus Lite (embedded) at {MILVUS_LITE_DB} ...")
        return MilvusClient(MILVUS_LITE_DB), None
    except Exception:
        pass

    try:
        from milvus import default_server  # type: ignore
        print("Starting embedded Milvus via legacy 'milvus' package ...")
        # Optionally set a base dir via env MILVUS_LEGACY_BASE
        base = os.getenv("MILVUS_LEGACY_BASE")
        if base:
            try:
                default_server.set_base_dir(base)
            except Exception:
                pass
        default_server.start()
        port = getattr(default_server, "listen_port", 19530)
        uri = f"http://127.0.0.1:{port}"
        print(f"Legacy server started on {uri}")
        client = MilvusClient(uri=uri)
        return client, default_server
    except Exception as e:
        msg = (
            "No embedded Milvus available on this platform.\n"
            "Tried: milvus-lite (embedded DB) and milvus (legacy server).\n"
            f"Error: {e}\n\n"
            "Options:\n"
            "  1) Run inside WSL2 Ubuntu, then 'pip install -r requirements.txt' and rerun.\n"
            "  2) Use Milvus Standalone via Docker and connect to http://localhost:19530.\n"
        )
        raise RuntimeError(msg)

def insert_documents(texts: list, metadata_list: list):
    client, legacy_server = _get_client()

    if client.has_collection(collection_name=MILVUS_COLLECTION):
        print(f"Collection '{MILVUS_COLLECTION}' already exists.")
    else:
        print(f"Creating collection '{MILVUS_COLLECTION}'...")
        # Use 'embedding' as the field name to match standard practices
        client.create_collection(
            collection_name=MILVUS_COLLECTION,
            dimension=VECTOR_DIM,
            vector_field_name="embedding"
        )
        print("Collection created successfully.")

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)
    
    print(f"Generating embeddings for {len(texts)} texts...")
    embeddings = model.encode(texts)
    
    print("Inserting into Milvus (Lite)...")
    data = [
        {
            "id": i, 
            "embedding": embedding.tolist(),
            "text": text,
            "metadata": metadata
        }
        for i, (text, metadata, embedding) in enumerate(zip(texts, metadata_list, embeddings))
    ]
    
    res = client.insert(collection_name=MILVUS_COLLECTION, data=data)
    print(f"Inserted {res['insert_count']} records into '{MILVUS_COLLECTION}'.")
    return res

if __name__ == "__main__":
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "PostgreSQL with pgvector gives you relational power alongside vector search algorithms.",
        "Milvus Lite lets you run vector search locally without Docker."
    ]
    
    sample_metadata = [
        {"source": "idiom"},
        {"source": "documentation"},
        {"source": "cloud_info"}
    ]
    
    insert_documents(sample_texts, sample_metadata)
    print("All tasks completed.")
