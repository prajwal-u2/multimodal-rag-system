import os
import sys
sys.path.append(os.path.dirname(__file__))

import streamlit as st
from PIL import Image

from retriever import Retriever
from reranker import Reranker
from generator import Generator

EMBEDDINGS_DIR = os.path.join(os.path.dirname(__file__), "..", "embeddings")

st.set_page_config(page_title="Multimodal RAG", layout="wide")
st.title("Multimodal RAG - Networking Lectures")


# load models once and cache so they dont reload on every query
@st.cache_resource
def load_models():
    retriever = Retriever()
    reranker = Reranker()
    generator = Generator()
    return retriever, reranker, generator


# check index exists before loading
if not os.path.exists(os.path.join(EMBEDDINGS_DIR, "index.faiss")):
    st.error("No index found. Run `python app/main.py` first to ingest the PDFs.")
    st.stop()

retriever, reranker, generator = load_models()

query = st.text_input("Ask a question about the lectures:", placeholder="e.g. explain subnetting")

if query:
    with st.spinner("Retrieving and generating answer..."):
        results = retriever.retrieve(query, k=15)
        reranked = reranker.rerank(query, results, top_k=5)
        answer = generator.generate(query, reranked)

    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Sources")
    text_chunks = [r for r in reranked if r["type"] == "text"]
    image_chunks = [r for r in reranked if r["type"] == "image"]

    # show text sources in expander
    with st.expander(f"Text chunks ({len(text_chunks)})"):
        for r in text_chunks:
            st.markdown(f"**{r['file']} | Page {r['page']}** — rerank score: `{r['rerank_score']:.3f}`")
            st.text(r["content"][:300])
            st.divider()

    # show slide images
    if image_chunks:
        st.markdown("**Slide Images**")
        cols = st.columns(min(len(image_chunks), 3))
        for i, r in enumerate(image_chunks):
            with cols[i % 3]:
                img = Image.open(r["content"])
                st.image(img, caption=f"{r['file']} | Page {r['page']}", use_container_width=True)
