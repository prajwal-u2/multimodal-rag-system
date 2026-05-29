import os
import sys
sys.path.append(os.path.dirname(__file__))

import requests
import streamlit as st
from PIL import Image

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Multimodal RAG", layout="wide")
st.title("Multimodal RAG - Networking Lectures")

# check api is running
try:
    requests.get(f"{API_URL}/health", timeout=2)
except Exception:
    st.error("API is not running. Start it with: uvicorn app.api:app --reload")
    st.stop()

query = st.text_input("Ask a question about the lectures:", placeholder="e.g. explain subnetting")

if query:
    with st.spinner("Retrieving and generating answer..."):
        response = requests.post(f"{API_URL}/query", json={"query": query})
        data = response.json()

    answer = data["answer"]
    chunks = data["chunks"]

    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Sources")
    text_chunks = [r for r in chunks if r["type"] == "text"]
    image_chunks = [r for r in chunks if r["type"] == "image"]

    with st.expander(f"Text chunks ({len(text_chunks)})"):
        for r in text_chunks:
            st.markdown(f"**{r['file']} | Page {r['page']}** — rerank score: `{r['rerank_score']:.3f}`")
            st.text(r["content"][:300])
            st.divider()

    if image_chunks:
        st.markdown("**Slide Images**")
        cols = st.columns(min(len(image_chunks), 3))
        for i, r in enumerate(image_chunks):
            with cols[i % 3]:
                img = Image.open(r["content"])
                st.image(img, caption=f"{r['file']} | Page {r['page']}", use_container_width=True)
