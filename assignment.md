# AI Engineer Take-Home Assignment (30 minutes)

**Build a Smart Search Function for PyWA Documentation**

## Overview
You'll implement the core retrieval logic for a RAG chatbot that answers questions about the PyWA library (Python WhatsApp API). We've handled most of the setup - your job is to implement the smart search and ranking.
Feel free to change any existing code if required (or if you run into any issues :wink:)

## What's Already Done (Just Run This)
```bash
# This single command sets up everything:
python setup_data.py
```

This will:
- ✅ Download PyWA documentation
- ✅ Process it into chunks 
- ✅ Create ChromaDB with embeddings
- ✅ Install all dependencies
- ✅ Generate `pywa_chunks.json` for your use

## Your Assignment (30 minutes)

**File**: `assignment.py` (provided as template)

**Task**: Implement the `search_and_answer()` function

### Requirements:
1. **Semantic Search**: Query ChromaDB for top 5 semantically similar chunks
2. **Keyword Boosting**: Find chunks with exact matches for function names (e.g. `send_message`, `send_text`, `webhook`)
3. **Smart Ranking**: Combine semantic similarity + keyword matches
4. **Answer Generation**: Create a simple answer using the top chunks

### Expected Output Format:
```python
{
    "answer": "Based on the PyWA documentation, to send a message...",
    "sources": ["https://pywa.readthedocs.io/en/latest/content/errors/flows_errors.html", "..."],
    "top_chunks": [
        {"content": "...", "score": 0.95, "source": "..."},
        {"content": "...", "score": 0.87, "source": "..."},
        {"content": "...", "score": 0.82, "source": "..."}
    ]
}
```

### Test Questions (Provided):
- "How do I send a WhatsApp message using PyWA?"
- "What are the authentication requirements for PyWA?"
- "How do I handle incoming webhooks?"
- "What's the difference between send_message and send_text?"
- "How do I send media files through PyWA?"

### Implementation Hints:
```python
# 1. Query ChromaDB for semantic search
results = collection.query(
    query_texts=[question],
    n_results=5
)

# 2. Keyword boost for exact matches
for chunk in all_chunks:
    if "send_message" in chunk['content'].lower():
        # Boost this chunk's score

# 3. Combine scores and rank
final_score = semantic_score + keyword_boost

# 4. Generate answer from top chunks (Reach out to us for a Gemini API key if you need it)
answer = f"Based on the PyWA documentation, {context_summary}..."
```

## What You Have Access To:

### ChromaDB Collection:
```python
collection = client.get_collection("pywa_docs")
# Query with: collection.query(query_texts=[question], n_results=5)
```

### Raw Chunks (JSON):
```python
# Load with:
with open('pywa_chunks.json', 'r') as f:
    chunks_data = json.load(f)
```

### Pre-loaded Model:
```python
model = SentenceTransformer('all-MiniLM-L6-v2')
```

## Testing Your Solution:
```bash
python assignment.py
```

## What We're Looking For:
- ✅ **Does it work?** Can we run it and get reasonable answers?
- ✅ **Smart retrieval**: Good combination of semantic + keyword matching
- ✅ **Code quality**: Clean, readable implementation
- ✅ **Practical results**: Answers that actually help users

## What You Don't Need:
- ❌ Complex reranking algorithms
- ❌ Perfect error handling
- ❌ Database optimization
- ❌ API endpoints (just the function)

## File Structure After Setup:
```
├── assignment.py          # ← YOUR CODE HERE
├── setup_data.py          # Setup script (provided)
├── data
    ├── download_docs.py       # Doc scraper (provided)  
    ├── process_docs.py        # Doc processor (provided)
├── pywa_chunks.json       # Raw chunks (generated)
├── chroma_db/            # ChromaDB database (generated)
└── data/                 # Downloaded docs (generated)
```

## Tight Timeline Expectation:
This should be a focused implementation of search logic, not a full system build.

---

**Ready to start?** 
1. Run `python setup_chromadb.py` 
2. Open `assignment.py`
3. Implement `search_and_answer()`
4. Test with `python assignment.py`

Good luck! 🚀