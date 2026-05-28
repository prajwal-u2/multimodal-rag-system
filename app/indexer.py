import os
import faiss
import pickle
import numpy as np

EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), "..", "embeddings")

class Indexer:
    def __init__(self):
        os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
        self.index_path = os.path.join(EMBEDDINGS_DIR, "index.faiss")
        self.metadata_path = os.path.join(EMBEDDINGS_DIR, "metadata.pkl")

    def build_index(self, text_embeddings, image_embeddings, chunks):
        # stack text and image embeddings into one array
        all_embeddings = np.vstack([text_embeddings, image_embeddings])
        all_embeddings = all_embeddings.astype("float32")  # faiss requires float32

        # normalize so cosine similarity works correctly with IndexFlatIP
        faiss.normalize_L2(all_embeddings)

        # build the index - IP means inner product (cosine similarity after normalization)
        dim = all_embeddings.shape[1]  # should be 512 for CLIP
        index = faiss.IndexFlatIP(dim)
        index.add(all_embeddings)

        print(f"index built with {index.ntotal} vectors of dimension {dim}")

        # save index to disk
        faiss.write_index(index, self.index_path)
        print(f"index saved to {self.index_path}")

        # build metadata list - same order as embeddings
        # text chunks first, then image chunks (matches the vstack order)
        text_chunks = [c for c in chunks if c["type"] == "text"]
        image_chunks = [c for c in chunks if c["type"] == "image"]
        metadata = text_chunks + image_chunks

        with open(self.metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        print(f"metadata saved to {self.metadata_path}")

        return index, metadata
