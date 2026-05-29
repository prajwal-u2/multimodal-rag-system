import os
import sys
sys.path.append(os.path.dirname(__file__))

import numpy as np
from sentence_transformers import SentenceTransformer
from retriever import Retriever
from reranker import Reranker

TEST_CASES = [
    {
        "question": "What is subnetting?",
        "ground_truth": "Subnetting is the process of dividing a network into smaller sub-networks called subnets. Each subnet shares the same network address but has a different host range."
    },
    {
        "question": "How does the Distance Vector Algorithm work?",
        "ground_truth": "The Distance Vector Algorithm works by having each node maintain a vector of distances to all other nodes. Nodes periodically share their distance vectors with neighbors and update their own using the Bellman-Ford equation."
    },
    {
        "question": "What is NAT?",
        "ground_truth": "NAT stands for Network Address Translation. It allows multiple devices on a local network to share a single public IP address by translating private IP addresses to a public one when packets leave the network."
    },
    {
        "question": "What is the difference between routing and forwarding?",
        "ground_truth": "Routing is the process of determining the path a packet should take across a network, while forwarding is the actual process of moving a packet from an input port to the correct output port based on the forwarding table."
    },
    {
        "question": "What is CIDR?",
        "ground_truth": "CIDR stands for Classless Inter-Domain Routing. It is a method for allocating IP addresses and routing that replaces the old class-based system, allowing more flexible allocation of IP address blocks using prefix notation like 192.168.0.0/24."
    },
]


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def best_text_similarity(model, gt_embedding, chunks):
    # compare GT only against text chunks
    text_chunks = [c["content"] for c in chunks if c["type"] == "text"]
    if not text_chunks:
        return 0.0, 0
    embeddings = model.encode(text_chunks)
    similarities = [cosine_similarity(gt_embedding, e) for e in embeddings]
    return max(similarities), len(text_chunks)


def run_evaluation():
    print("loading sentence transformer for evaluation...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    retriever = Retriever()
    reranker = Reranker()

    header = f"{'Question':<38} {'No Rerank':>10} {'Reranked':>10} {'Diff':>8} {'Chunks':>12}"
    print("\n" + "="*78)
    print(header)
    print("="*78)

    all_no_rerank, all_reranked = [], []

    for case in TEST_CASES:
        q = case["question"]
        gt = case["ground_truth"]
        gt_emb = model.encode(gt)

        # without reranker - top 5 from CLIP
        raw = retriever.retrieve(q, k=5)
        score_no_rerank, _ = best_text_similarity(model, gt_emb, raw)

        # with reranker - top 15 from CLIP reranked to 5 + matching images
        reranked = reranker.rerank(q, retriever.retrieve(q, k=15), top_k=5)
        score_reranked, _ = best_text_similarity(model, gt_emb, reranked)

        diff = score_reranked - score_no_rerank
        diff_str = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"

        n_text = sum(1 for c in reranked if c["type"] == "text")
        n_img = sum(1 for c in reranked if c["type"] == "image")
        print(f"{q[:38]:<38} {score_no_rerank:>10.3f} {score_reranked:>10.3f} {diff_str:>8} text={n_text},img={n_img}")

        all_no_rerank.append(score_no_rerank)
        all_reranked.append(score_reranked)

    print("-"*78)
    avg_no = sum(all_no_rerank) / len(all_no_rerank)
    avg_re = sum(all_reranked) / len(all_reranked)
    diff = avg_re - avg_no
    diff_str = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"
    print(f"{'AVERAGE':<38} {avg_no:>10.3f} {avg_re:>10.3f} {diff_str:>8}")

    print("\nColumns:")
    print("  No Rerank = top 5 from CLIP (text similarity scored)")
    print("  Reranked  = top 15 from CLIP reranked to 5 + matching slide images")


if __name__ == "__main__":
    run_evaluation()
