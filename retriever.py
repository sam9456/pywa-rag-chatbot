import json
from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import List, Any, Dict
import chromadb
from chromadb.config import Settings

# ----------- SETUP ------------

# Set up ChromaDB client and collection
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pywa_docs")

# Load all chunks
with open('pywa_chunks.json', 'r') as f:
    all_chunks = json.load(f)

new_chunks = []
for idx, chunk in enumerate(all_chunks):
    if isinstance(chunk, dict):
        if "id" not in chunk:
            chunk["id"] = str(idx)
        new_chunks.append(chunk)
    elif isinstance(chunk, str):
        new_chunks.append({"content": chunk, "id": str(idx)})
all_chunks = new_chunks


KEYWORDS = ["send_message", "send_text", "webhook", "authenticate", "media", "file"]  # Expand as necessary

# ------------ CORE LOGIC --------------

def search_and_answer(question: str) -> Dict[str, Any]:
    # 1. Semantic Search from ChromaDB
    results = collection.query(query_texts=[question], n_results=5)
    ids = results['ids'][0]
    contents = results['documents'][0]
    scores = results.get('distances', results.get('similarities', [[]]))[0]
    sources = [meta['source_file'] for meta in results['metadatas'][0]]

    chunks = {}
    for cid, content, score, source in zip(ids, contents, scores, sources):
        chunks[cid] = {
            "id": cid,
            "content": content,
            "score": float(score),
            "source": source,
            "keyword_boost": 0.0,
        }

    # 2. Keyword Boosting
    question_lower = question.lower()
    for chunk in all_chunks:
        lowered = chunk["content"].lower()
        if any((k in lowered and k in question_lower) for k in KEYWORDS):
            boost = 0.2
            cid = chunk["id"]
            if cid in chunks:
                chunks[cid]["score"] += boost
                chunks[cid]["keyword_boost"] = boost
            else:
                chunks[cid] = {
                    "id": cid,
                    "content": chunk["content"],
                    "score": boost,
                    "source": chunk["source"],
                    "keyword_boost": boost,
                }

    # 3. Smart Final Ranking
    top_chunks = sorted(chunks.values(), key=lambda x: x["score"], reverse=True)[:5]

    # 4. Answer Generation: Composing simple context
    answer_content = " ".join([c["content"] for c in top_chunks[:2]])
    answer = f"Based on the PyWA documentation, {answer_content}"

    sources = list({c["source"] for c in top_chunks})

    return {
        "answer": answer.strip(),
        "sources": sources,
        "top_chunks": [
            {"content": c["content"], "score": c["score"], "source": c["source"]}
            for c in top_chunks
        ]
    }

# ------------- FASTAPI APP --------------

app = FastAPI()

class QARequest(BaseModel):
    question: str

@app.post("/answer")
async def rag_answer(payload: QARequest):
    if not payload.question:
        return {"error": "Missing question"}
    return search_and_answer(payload.question)
