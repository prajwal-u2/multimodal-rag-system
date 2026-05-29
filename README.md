# Multimodal RAG System

A Retrieval-Augmented Generation pipeline that understands both text and images — built from scratch using open-source models and the OpenAI API.

---

## What I Built and Why

Most RAG systems treat documents as plain text. But real-world documents — lecture slides, research papers, technical manuals — carry meaning in their diagrams, charts, and visual layouts too. This project explores what it takes to build a RAG system that retrieves and reasons over both.

The domain: university-level computer networking lecture slides (PDFs). The goal: ask natural language questions and get answers grounded in both the text and visual content of those slides.

---

## System Architecture

```
PDF Documents
     │
     ▼
┌──────────-┐      ┌──────────┐     ┌──────────┐
│  Chunker  │ ────▶│ Embedder │────▶│  Indexer │
│ (PyMuPDF) │      │  (CLIP)  │     │  (FAISS) │
└─────────-─┘      └──────────┘     └──────────┘
                                        │
                                        ▼
                               ┌─────────────────┐
                    Query ────▶│    Retriever    │
                               │ (CLIP + FAISS)  │
                               └─────────────────┘
                                        │
                                        ▼
                               ┌─────────────────┐
                               │    Reranker     │
                               │ (Cross-Encoder) │
                               └─────────────────┘
                                        │
                                        ▼
                               ┌─────────────────┐
                               │    Generator    │
                               │   (GPT-4o)      │
                               └─────────────────┘
                                        │
                                        ▼
                                     Answer
```

---

## Key Technical Decisions and What I Learned

### 1. Page-Level Chunking
Rather than fixed-size text chunking, each PDF page becomes one text chunk and one image chunk. Lecture slides are designed so each page = one concept — so page-level chunking preserves semantic units naturally.

### 2. CLIP for Multimodal Embeddings
The core challenge in multimodal RAG is getting text and images into the **same vector space** so they can be searched together. CLIP (Contrastive Language-Image Pretraining) solves this — it was trained on 400M image-text pairs so that "a diagram of a routing table" and an actual routing table image land near each other in embedding space.

This means one FAISS index stores both text and image vectors, and a text query can retrieve both.

### 3. Hybrid Retrieval Strategy — Two Approaches to Image Retrieval

**Approach 1 — Pure similarity search (what we tried first):**
Text and image embeddings are stored in the same FAISS index. A text query searches across both. In theory, CLIP's shared embedding space means a query like "explain the routing table diagram" should score high against both the text chunk and the slide image.

In practice, CLIP text→text similarity consistently outscored text→image similarity for short factual queries. Images rarely appeared in the top-k results — text chunks dominated every time. This was confirmed through evaluation: retrieval scores with and without images in the index were identical.

**Approach 2 — Page-matched image injection (what we use):**
Since each image comes from the same slide as its text chunk, if the text chunk is relevant, the image is relevant too. The retriever now automatically appends the slide image for every text chunk it retrieves — no similarity threshold needed.

This guarantees images always reach the generator, and the reranker filters images down to only those matching the top reranked text chunks. This gave consistent `text=5, img=5` results where both modalities are grounded in the same source pages.

### 4. Two-Stage Retrieval with Reranking
- **Stage 1 — CLIP retrieval (k=15):** Fast approximate search using vector similarity. Casts a wide net.
- **Stage 2 — Cross-encoder reranking (top 5):** A cross-encoder reads the query and each chunk *together* (not as separate vectors), giving much more accurate relevance scores. Slower but only runs on 15 candidates.

This is the standard retrieve-then-rerank pattern used in production RAG systems.

### 5. Multimodal Generation with GPT-4o
The final prompt to GPT-4o contains:
- System instructions
- The user's question
- Top 5 reranked text chunks with source citations
- Slide images as base64-encoded content blocks

GPT-4o reads both the text and the images before generating an answer, making the generation step genuinely multimodal.

### 6. Evaluation Without Ground Truth Labels
Rather than manual labeling, retrieval quality is measured by embedding the ground truth answer and computing cosine similarity against retrieved chunks using `all-MiniLM-L6-v2`. This gives a quantitative signal for comparing retrieval strategies (no reranker vs reranker) without needing annotated datasets.

---

## Stack

| Component | Tool |
|-----------|------|
| PDF parsing | PyMuPDF |
| Multimodal embeddings | CLIP (`openai/clip-vit-base-patch32`) |
| Vector search | FAISS |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generation | GPT-4o (OpenAI API) |
| Evaluation embeddings | `all-MiniLM-L6-v2` |
| API | FastAPI |
| UI | Streamlit |

---

## Project Structure

```
multimodal-rag-system/
├── app/
│   ├── chunker.py      # PDF parsing — text chunks + slide image rendering
│   ├── embedder.py     # CLIP embeddings for text and images
│   ├── indexer.py      # FAISS index building and persistence
│   ├── retriever.py    # Query encoding + vector search + page-matched images
│   ├── reranker.py     # Cross-encoder reranking + image filtering
│   ├── generator.py    # Multimodal prompt construction + GPT-4o generation
│   ├── evaluate.py     # Retrieval quality comparison with/without reranker
│   ├── api.py          # FastAPI backend
│   ├── ui.py           # Streamlit frontend
│   └── main.py         # End-to-end pipeline runner
├── data/               # Input PDFs
├── chunks/             # Extracted slide images (generated)
├── embeddings/         # FAISS index + metadata (generated)
└── requirements.txt
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
OPENAI_API_KEY=your-key-here
```

Run ingestion (chunks + embeds + indexes all PDFs):
```bash
python app/main.py
```

Start the API and UI:
```bash
# Terminal 1
uvicorn app.api:app --workers 1

# Terminal 2
streamlit run app/ui.py
```
