import json
import re
from pathlib import Path
from typing import Dict, List, Optional
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, raw_docs_dir: str = "data/raw_docs", 
                 processed_docs_dir: str = "data/processed_docs"):
        self.raw_docs_dir = Path(raw_docs_dir)
        self.processed_docs_dir = Path(processed_docs_dir)
        self.processed_docs_dir.mkdir(parents=True, exist_ok=True)
        
        # Load metadata
        self.metadata_file = self.raw_docs_dir / "metadata.json"
        with open(self.metadata_file, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

    def clean_text(self, text: str) -> str:
        """Clean the text content."""
        # Remove reStructuredText artifacts
        text = re.sub(r'\u00b6', '', text)  # Remove pilcrow symbols
        
        # Clean up code blocks - ensure they're properly formatted
        text = re.sub(r'```\s*\n', '```\n', text)
        text = re.sub(r'\n\s*```', '\n```', text)
        
        # Remove consecutive newlines while preserving code blocks
        lines = text.split('\n')
        cleaned_lines = []
        in_code_block = False
        
        for line in lines:
            if line.strip().startswith('```'):
                in_code_block = not in_code_block
                cleaned_lines.append(line)
            elif in_code_block:
                cleaned_lines.append(line)
            else:
                cleaned_line = line.strip()
                if cleaned_line or (cleaned_lines and cleaned_lines[-1].strip()):
                    cleaned_lines.append(cleaned_line)
        
        text = '\n'.join(cleaned_lines)
        
        # Normalize whitespace in non-code sections
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()

    def split_into_chunks(self, text: str, chunk_size: int = 1000, 
                         overlap: int = 100) -> List[str]:
        """Split text into overlapping chunks, preserving code blocks."""
        chunks = []
        current_chunk = []
        current_length = 0
        in_code_block = False
        code_block_buffer = []
        
        for line in text.split('\n'):
            # Handle code block markers
            if line.strip().startswith('```'):
                in_code_block = not in_code_block
                if in_code_block:
                    code_block_buffer = [line]
                else:
                    code_block_buffer.append(line)
                    block_text = '\n'.join(code_block_buffer)
                    current_chunk.append(block_text)
                    current_length += len(block_text)
                continue
            
            # If in code block, add to buffer
            if in_code_block:
                code_block_buffer.append(line)
                continue
            
            # Regular text processing
            if current_length + len(line) > chunk_size:
                # Save current chunk
                chunk_text = '\n'.join(current_chunk)
                if chunk_text.strip():
                    chunks.append(chunk_text)
                
                # Start new chunk with overlap
                if chunks:
                    # Find a good overlap point
                    overlap_text = chunks[-1].split('\n')[-3:]  # Take last 3 lines for overlap
                    current_chunk = overlap_text
                    current_length = sum(len(line) for line in overlap_text)
                else:
                    current_chunk = []
                    current_length = 0
            
            current_chunk.append(line)
            current_length += len(line)
        
        # Add the last chunk if it exists
        if current_chunk:
            chunk_text = '\n'.join(current_chunk)
            if chunk_text.strip():
                chunks.append(chunk_text)
        
        return chunks

    def process_document(self, filename: str) -> Optional[Dict]:
        """Process a single document and return its metadata."""
        try:
            # Get document metadata
            doc_metadata = self.metadata['documents'].get(filename)
            if not doc_metadata:
                logger.warning(f"No metadata found for {filename}")
                return None

            # Read raw content
            raw_file = self.raw_docs_dir / filename
            with open(raw_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Clean content
            cleaned_content = self.clean_text(content)

            # Split into chunks
            chunks = self.split_into_chunks(cleaned_content)

            # Create processed filename
            processed_filename = f"processed_{filename}"
            processed_filepath = self.processed_docs_dir / processed_filename

            # Prepare document data
            document_data = {
                'chunks': chunks,
                'metadata': doc_metadata,
                'processing_metadata': {
                    'processed_date': datetime.now().isoformat(),
                    'num_chunks': len(chunks),
                    'average_chunk_size': sum(len(chunk) for chunk in chunks) / len(chunks),
                    'original_file': str(raw_file),
                    'processed_file': str(processed_filepath)
                }
            }

            # Save processed content
            with open(processed_filepath, 'w', encoding='utf-8') as f:
                json.dump(document_data, f, indent=2, ensure_ascii=False)

            # Update metadata with processed file information
            doc_metadata.update({
                'processed_file': str(processed_filepath),
                'num_chunks': len(chunks),
                'processing_date': document_data['processing_metadata']['processed_date']
            })
            
            return doc_metadata

        except Exception as e:
            logger.error(f"Error processing {filename}: {str(e)}")
            return None

    def process_all_documents(self):
        """Process all documents and update metadata."""
        logger.info("Starting document processing")
        processed_count = 0
        error_count = 0
        
        for filename in self.metadata['documents'].keys():
            logger.info(f"Processing {filename}")
            updated_metadata = self.process_document(filename)
            
            if updated_metadata:
                self.metadata['documents'][filename] = updated_metadata
                processed_count += 1
            else:
                error_count += 1

        # Update metadata file
        self.metadata['processing_info'] = {
            'last_processed': datetime.now().isoformat(),
            'total_documents': processed_count + error_count,
            'successful': processed_count,
            'failed': error_count
        }

        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"Document processing complete. Processed: {processed_count}, Errors: {error_count}")

if __name__ == "__main__":
    processor = DocumentProcessor()
    processor.process_all_documents()