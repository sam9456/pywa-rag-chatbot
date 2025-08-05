import json
from typing import List, Any, Dict
import chromadb
from chromadb.config import Settings

# ----------- SETUP ------------

# Set up ChromaDB client and collection
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pywa_docs")

# Load all chunks correctly: expect JSON with {"chunks": [...]}
with open('pywa_chunks.json', 'r') as f:
    chunks_data = json.load(f)
    all_chunks = chunks_data.get('chunks', [])

# Ensure all chunks have 'id' and 'content' keys and consistent format
new_chunks = []
for idx, chunk in enumerate(all_chunks):
    if isinstance(chunk, dict):
        if "id" not in chunk:
            chunk["id"] = str(idx)
        if "content" not in chunk:
            chunk["content"] = ""
        # Ensure optional 'source' field exists (empty string if missing)
        if "source" not in chunk:
            chunk["source"] = ""
        new_chunks.append(chunk)
    else:
        # If a chunk is just a string (should not happen), make dict
        new_chunks.append({"content": str(chunk), "id": str(idx), "source": ""})
all_chunks = new_chunks


# Expand as necessary with relevant PyWA keywords
KEYWORDS = ["send_message", "send_text", "webhook", "authenticate", "media", "file"]

# ------------ CORE LOGIC --------------

def search_and_answer(question: str) -> Dict[str, Any]:
    try:
        # 1. Semantic search: query ChromaDB for top 5 results
        results = collection.query(query_texts=[question], n_results=5)
    except Exception as e:
        return {"error": f"Failed to query ChromaDB: {e}"}

    ids = results.get('ids', [[]])[0]
    contents = results.get('documents', [[]])[0]
    scores = results.get('distances', results.get('similarities', [[]]))[0]
    metas = results.get('metadatas', [[]])[0]

    # Build chunk dictionary from search results
    chunks = {}
    for cid, content, score, meta in zip(ids, contents, scores, metas):
        chunks[cid] = {
            "id": cid,
            "content": content,
            "score": float(score),
            "source": meta.get('source_file', '') if meta else '',
            "keyword_boost": 0.0,
        }

    question_lower = question.lower()

    # 2. Keyword Boosting: boost any chunk containing keywords, regardless of question words
    for chunk in all_chunks:
        lowered_content = chunk["content"].lower()
        relevant_keywords = [k for k in KEYWORDS if k in lowered_content]
        if relevant_keywords:
            boost = 0.2 * len(relevant_keywords)  # boost proportional to keyword count
            cid = chunk["id"]
            if cid in chunks:
                chunks[cid]["score"] += boost
                chunks[cid]["keyword_boost"] = boost
            else:
                chunks[cid] = {
                    "id": cid,
                    "content": chunk["content"],
                    "score": boost,
                    "source": chunk.get("source", ""),
                    "keyword_boost": boost,
                }

    # 3. Smart Final Ranking: sort all chunks by score descending
    top_chunks = sorted(chunks.values(), key=lambda x: x["score"], reverse=True)[:5]

    # 4. Answer Generation: summarize more simply by concatenating best two
    # --- could be extended with NLP summarization ---
    answer_content = " ".join([c["content"] for c in top_chunks[:2]])
    answer = f"Based on the PyWA documentation, here is what I found: {answer_content}"

    sources = sorted({c["source"] for c in top_chunks if c["source"]})

    return {
        "answer": answer.strip(),
        "sources": sources,
        "top_chunks": [
            {"content": c["content"], "score": c["score"], "source": c["source"]}
            for c in top_chunks
        ],
    }


# ------------- SIMPLE TESTING -------------

if __name__ == "__main__":
    test_questions = [
        "How do I send a WhatsApp message?",
        "How can I authenticate using webhook?",
        "How to upload media files?",
    ]
    for q in test_questions:
        print(f"\nQ: {q}")
        response = search_and_answer(q)
        if "error" in response:
            print("Error:", response["error"])
        else:
            print("Answer:", response["answer"])
            print("Sources:", response["sources"])
            print("Top Chunks scores:", [(c['score'], c['source']) for c in response["top_chunks"]])
