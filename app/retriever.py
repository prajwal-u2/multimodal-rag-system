import os
import faiss
import pickle
import numpy as np
import torch
from transformers import CLIPProcessor, CLIPModel

EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), "..", "embeddings")

class Retriever:
    def __init__(self):
        # load the saved index and metadata
        index_path = os.path.join(EMBEDDINGS_DIR, "index.faiss")
        metadata_path = os.path.join(EMBEDDINGS_DIR, "metadata.pkl")

        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"loaded index with {self.index.ntotal} vectors")
        print(f"loaded {len(self.metadata)} metadata entries")

        # load clip just for the text encoder
        print("loading CLIP model...")
        model_name = "openai/clip-vit-base-patch32"
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    def retrieve(self, query, k=5):
        # embed the query using CLIP text encoder
        inputs = self.processor(
            text=query,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        )
        with torch.no_grad():
            query_vec = self.model.get_text_features(**inputs)

        # convert to numpy and normalize - same as we did at index time
        query_vec = query_vec.squeeze().numpy().astype("float32")
        query_vec = query_vec.reshape(1, -1)  # faiss expects shape (1, 512)
        faiss.normalize_L2(query_vec)

        # search - D is distances, I is indexes
        D, I = self.index.search(query_vec, k)

        # map indexes back to metadata
        results = []
        for i, idx in enumerate(I[0]):
            result = self.metadata[idx].copy()
            result["score"] = float(D[0][i])  # attach similarity score
            results.append(result)

        return results
