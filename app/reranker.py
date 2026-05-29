from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self):
        # cross-encoder looks at query + chunk together, more accurate than CLIP retrieval
        print("loading reranker model...")
        self.model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def rerank(self, query, results, top_k=5):
        # cross-encoder only works on text, so skip image chunks
        text_results = [r for r in results if r["type"] == "text"]
        image_results = [r for r in results if r["type"] == "image"]

        if not text_results:
            return results[:top_k]

        # build pairs of (query, chunk_text) for the cross-encoder to score
        pairs = [(query, r["content"]) for r in text_results]
        scores = self.model.predict(pairs)

        # attach rerank score and sort by it
        for i, r in enumerate(text_results):
            r["rerank_score"] = float(scores[i])

        reranked = sorted(text_results, key=lambda x: x["rerank_score"], reverse=True)

        # take top_k text results, add back image results at the end
        # always pass all image results to generator for multimodal context
        return reranked[:top_k] + image_results
