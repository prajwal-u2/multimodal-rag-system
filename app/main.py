import os
import sys
sys.path.append(os.path.dirname(__file__))

from chunker import Chunker
from embedder import Embedder
from indexer import Indexer
from retriever import Retriever

EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), "..", "embeddings")


def run_ingestion():
    # step 1 - chunk all pdfs
    print("\n--- CHUNKING ---")
    chunker = Chunker()
    chunks = chunker.chunk_all_pdfs_page_render()

    # step 2 - embed all chunks
    print("\n--- EMBEDDING ---")
    embedder = Embedder()
    text_emb, image_emb = embedder.embed_all(chunks)

    # step 3 - build and save faiss index
    print("\n--- INDEXING ---")
    indexer = Indexer()
    indexer.build_index(text_emb, image_emb, chunks)

    print("\n ingestion complete!")


def run_retrieval(query, k=5):
    print(f"\n--- RETRIEVAL ---")
    print(f"query: '{query}'")

    retriever = Retriever()
    results = retriever.retrieve(query, k=k)

    print(f"\nTop {k} results:\n")
    for i, r in enumerate(results):
        print(f"[{i+1}] score={r['score']:.3f} | type={r['type']} | file={r['file']} | page={r['page']}")
        if r["type"] == "text":
            print(f"     {r['content'][:200]}...")
        elif r["type"] == "image":
            print(f"     image path: {r['content']}")
        print()

    return results


if __name__ == "__main__":
    index_exists = os.path.exists(os.path.join(EMBEDDINGS_DIR, "index.faiss"))

    if not index_exists:
        # first time - run the full ingestion pipeline
        print("no index found, running ingestion...")
        run_ingestion()
    else:
        print("index already exists, skipping ingestion")

    # test queries
    queries = [
        "how does IP addressing work?",
        "what is a routing table?",
        "explain subnetting",
    ]

    for query in queries:
        run_retrieval(query, k=3)
