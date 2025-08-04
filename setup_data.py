import json
import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path
import logging
from typing import List, Dict
import subprocess
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# def install_dependencies():
#     """Install required dependencies."""
#     dependencies = [
#         "chromadb",
#         "sentence-transformers",
#         "requests",
#         "beautifulsoup4",
#         "fastapi",
#         "uvicorn"
#     ]
    
#     for dep in dependencies:
#         try:
#             subprocess.check_call([sys.executable, "-m", "pip", "install", dep])
#             logger.info(f"✅ Installed {dep}")
#         except subprocess.CalledProcessError as e:
#             logger.error(f"❌ Failed to install {dep}: {e}")

def setup_chromadb():
    """Set up ChromaDB with PyWA documentation chunks."""
    logger.info("Setting up ChromaDB with PyWA documentation...")
    
    # First, download and process docs
    logger.info("Step 1: Downloading PyWA documentation...")
    try:
        from setup.download_docs import PyWADocsDownloader
        downloader = PyWADocsDownloader()
        if not downloader.process_key_pages():
            logger.error("Failed to download documentation")
            return False
    except Exception as e:
        logger.error(f"Error downloading docs: {e}")
        return False
    
    # Process the docs into chunks
    logger.info("Step 2: Processing documents into chunks...")
    try:
        from setup.process_docs import DocumentProcessor
        processor = DocumentProcessor(
            raw_docs_dir="data/raw_docs",
            processed_docs_dir="data/processed_docs"
        )
        processor.process_all_documents()
    except Exception as e:
        logger.error(f"Error processing docs: {e}")
        return False
    
    # Load processed chunks
    logger.info("Step 3: Loading processed chunks...")
    processed_dir = Path("data/processed_docs")
    all_chunks = []
    all_metadata = []
    
    for processed_file in processed_dir.glob("processed_*.txt"):
        try:
            with open(processed_file, 'r', encoding='utf-8') as f:
                doc_data = json.load(f)
            
            for i, chunk in enumerate(doc_data['chunks']):
                if len(chunk.strip()) > 50:  # Only substantial chunks
                    all_chunks.append(chunk)
                    all_metadata.append({
                        'source_file': doc_data['metadata']['filename'],
                        'url': doc_data['metadata']['url'],
                        'title': doc_data['metadata']['title'],
                        'chunk_id': i,
                        'chunk_length': len(chunk)
                    })
        except Exception as e:
            logger.error(f"Error loading {processed_file}: {e}")
    
    logger.info(f"Loaded {len(all_chunks)} chunks from documentation")
    
    # Initialize sentence transformer
    logger.info("Step 4: Loading embedding model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Create ChromaDB collection
    logger.info("Step 5: Setting up ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Delete existing collection if it exists
    try:
        client.delete_collection("pywa_docs")
    except:
        pass
    
    collection = client.create_collection(
        name="pywa_docs",
        metadata={"description": "PyWA Documentation Chunks"}
    )
    
    # Generate embeddings and add to ChromaDB
    logger.info("Step 6: Generating embeddings and populating ChromaDB...")
    batch_size = 10
    
    for i in range(0, len(all_chunks), batch_size):
        batch_chunks = all_chunks[i:i + batch_size]
        batch_metadata = all_metadata[i:i + batch_size]
        
        # Generate embeddings
        embeddings = model.encode(batch_chunks).tolist()
        
        # Create IDs
        ids = [f"chunk_{i + j}" for j in range(len(batch_chunks))]
        
        # Add to collection
        collection.add(
            embeddings=embeddings,
            documents=batch_chunks,
            metadatas=batch_metadata,
            ids=ids
        )
        
        logger.info(f"Added batch {i//batch_size + 1}/{(len(all_chunks)-1)//batch_size + 1}")
    
    # Save chunks to JSON for easy access
    logger.info("Step 7: Saving chunks to JSON...")
    chunks_data = {
        'chunks': [
            {
                'id': f"chunk_{i}",
                'content': chunk,
                'metadata': metadata
            }
            for i, (chunk, metadata) in enumerate(zip(all_chunks, all_metadata))
        ],
        'total_chunks': len(all_chunks),
        'embedding_model': 'all-MiniLM-L6-v2'
    }
    
    with open('pywa_chunks.json', 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)
    
    # Test the setup
    logger.info("Step 8: Testing ChromaDB setup...")
    results = collection.query(
        query_texts=["How do I send a message?"],
        n_results=3
    )
    
    if results['documents'] and len(results['documents'][0]) > 0:
        logger.info("✅ ChromaDB setup successful!")
        logger.info(f"Sample result: {results['documents'][0][0][:100]}...")
        return True
    else:
        logger.error("❌ ChromaDB test query failed")
        return False

if __name__ == "__main__":
    print("🚀 Setting up PyWA RAG Chatbot environment...")
    
    # Install dependencies
    # print("\n📦 Installing dependencies...")
    # install_dependencies()
    
    # Setup ChromaDB
    print("\n🔧 Setting up ChromaDB...")
    success = setup_chromadb()
    
    if success:
        print("\n✅ Setup complete! You can now work on the assignment.")
        print("\nFiles created:")
        print("- ./chroma_db/ (ChromaDB database)")
        print("- pywa_chunks.json (Raw chunks for your use)")
        print("- data/ (Downloaded and processed docs)")
        print("\n🎯 Next: Implement the search_and_answer() function in assignment.py")
    else:
        print("\n❌ Setup failed. Check the logs above for errors.")