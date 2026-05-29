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


def best_chunk_similarity(model, gt_embedding, chunks):
    # find the most similar chunk to the ground truth
    text_chunks = [c["content"] for c in chunks if c["type"] == "text"]
    if not text_chunks:
        return 0.0

    chunk_embeddings = model.encode(text_chunks)
    similarities = [cosine_similarity(gt_embedding, ce) for ce in chunk_embeddings]
    return max(similarities)


def run_evaluation():
    print("loading sentence transformer for evaluation...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    retriever = Retriever()
    reranker = Reranker()

    print("\n" + "="*70)
    print(f"{'Question':<40} {'Without':>10} {'With':>10} {'Diff':>8}")
    print("="*70)

    scores_without, scores_with = [], []

    for case in TEST_CASES:
        q = case["question"]
        gt = case["ground_truth"]
        gt_embedding = model.encode(gt)

        # without reranker
        raw = retriever.retrieve(q, k=5)
        score_without = best_chunk_similarity(model, gt_embedding, raw)

        # with reranker
        reranked = reranker.rerank(q, retriever.retrieve(q, k=15), top_k=5)
        score_with = best_chunk_similarity(model, gt_embedding, reranked)

        diff = score_with - score_without
        diff_str = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"

        print(f"{q[:40]:<40} {score_without:>10.3f} {score_with:>10.3f} {diff_str:>8}")

        scores_without.append(score_without)
        scores_with.append(score_with)

    print("-"*70)
    avg_without = sum(scores_without) / len(scores_without)
    avg_with = sum(scores_with) / len(scores_with)
    diff = avg_with - avg_without
    diff_str = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"
    print(f"{'AVERAGE':<40} {avg_without:>10.3f} {avg_with:>10.3f} {diff_str:>8}")


if __name__ == "__main__":
    run_evaluation()
