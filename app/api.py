import os
import sys
sys.path.append(os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from pydantic import BaseModel

from retriever import Retriever
from reranker import Reranker
from generator import Generator

app = FastAPI()

# load models once on startup
retriever = Retriever()
reranker = Reranker()
generator = Generator()


class QueryRequest(BaseModel):
    query: str
    k: int = 15
    top_k: int = 5


class ChunkResponse(BaseModel):
    type: str
    content: str
    page: int
    file: str
    score: float
    rerank_score: float = 0.0


class QueryResponse(BaseModel):
    answer: str
    chunks: list[ChunkResponse]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    results = retriever.retrieve(request.query, k=request.k)
    reranked = reranker.rerank(request.query, results, top_k=request.top_k)
    answer = generator.generate(request.query, reranked)

    chunks = []
    for r in reranked:
        chunks.append(ChunkResponse(
            type=r["type"],
            content=r["content"],
            page=r["page"],
            file=r["file"],
            score=r.get("score", 0.0),
            rerank_score=r.get("rerank_score", 0.0),
        ))

    return QueryResponse(answer=answer, chunks=chunks)
