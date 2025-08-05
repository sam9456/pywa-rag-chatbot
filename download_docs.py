import os
import requests
from bs4 import BeautifulSoup
import json
from pathlib import Path
import logging
from datetime import datetime
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PyWADocsDownloader:
    def __init__(self, base_url="https://pywa.readthedocs.io/en/latest/"):
        self.base_url = base_url.rstrip('/')
        self.docs_dir = Path("data/raw_docs")
        self.processed_dir = Path("data/processed_docs")
        self.metadata_file = self.docs_dir / "metadata.json"
        
        # Create directories
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Key PyWA documentation pages to focus on
        self.key_pages = [
            "",  # Main page
            "content/getting-started.html",
            "content/client/api_reference.html",
            "content/client/client_reference.html",
            "content/handlers/handler_decorators.html",
            "content/handlers/handler_objects.html",
        ]
        
        # Initialize metadata structure
        self.metadata = {
            "scrape_info": {
                "date": datetime.now().isoformat(),
                "base_url": base_url,
                "target": "PyWA Documentation"
            },
            "documents": {}
        }
        
        logger.info(f"Initialized PyWA downloader with base URL: {self.base_url}")

    def download_page(self, url: str) -> Optional[str]:
        """Download a single page with error handling."""
        logger.info(f"Downloading page: {url}")
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            return response.text
        except requests.RequestException as e:
            logger.error(f"Error downloading {url}: {e}")
            return None

    def extract_content(self, html: str, url: str) -> Optional[Dict]:
        """Extract content and metadata from HTML."""
        logger.info(f"Extracting content from {url}")
        soup = BeautifulSoup(html, 'html.parser')
        
        # ReadTheDocs specific selectors
        content_selectors = [
            ('div', {'role': 'main'}),
            ('div', {'class': 'rst-content'}),
            ('div', {'class': 'document'}),
            ('article', {}),
            ('div', {'class': 'section'}),
            ('main', {})
        ]

        content = None
        selector_used = None
        for tag, attrs in content_selectors:
            element = soup.find(tag, attrs)
            if element:
                content = element
                selector_used = f"{tag} {attrs}"
                break

        if not content:
            logger.error("Could not find main content element")
            return None

        # Extract metadata
        title = soup.find('title')
        title_text = title.get_text() if title else "Untitled"
        
        # Clean up title (remove " — PyWA documentation" suffix)
        if " — " in title_text:
            title_text = title_text.split(" — ")[0]

        # Find section headers for structure
        headers = []
        for header in content.find_all(['h1', 'h2', 'h3']):
            header_text = header.get_text(strip=True)
            if header_text:  # Only add non-empty headers
                headers.append({
                    'level': int(header.name[1]),
                    'text': header_text
                })

        # Extract text content with structure preservation
        text_content = ''
        for element in content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'pre', 'code', 'ul', 'ol', 'div']):
            if element.name.startswith('h'):
                text_content += f"\n\n{'#' * int(element.name[1])} {element.get_text(strip=True)}\n"
            elif element.name == 'pre':
                text_content += f"\n```\n{element.get_text()}\n```\n"
            elif element.name == 'code' and element.parent.name != 'pre':
                text_content += f"`{element.get_text()}`"
            elif element.name in ['ul', 'ol']:
                for li in element.find_all('li', recursive=False):
                    text_content += f"\n* {li.get_text(strip=True)}"
                text_content += "\n"
            elif element.name == 'p':
                paragraph_text = element.get_text(strip=True)
                if paragraph_text:
                    text_content += f"\n{paragraph_text}\n"

        return {
            'content': text_content.strip(),
            'metadata': {
                'title': title_text,
                'url': url,
                'selector_used': selector_used,
                'headers': headers,
                'structure_type': 'rst',
                'extraction_date': datetime.now().isoformat(),
                'content_length': len(text_content.strip())
            }
        }

    def save_content(self, content_data: Dict, filename: str) -> Path:
        """Save content and update metadata."""
        # Save main content
        filepath = self.docs_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content_data['content'])

        # Update metadata
        self.metadata['documents'][filename] = {
            **content_data['metadata'],
            'local_file': str(filepath),
            'filename': filename
        }

        return filepath

    def save_metadata(self):
        """Save metadata to JSON file."""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2)
        logger.info(f"Metadata saved to {self.metadata_file}")

    def process_key_pages(self):
        """Process only the key PyWA documentation pages."""
        logger.info("Processing key PyWA documentation pages")
        
        for page_path in self.key_pages:
            url = f"{self.base_url}/{page_path}".rstrip('/')
            
            page_html = self.download_page(url)
            if not page_html:
                continue

            content_data = self.extract_content(page_html, url)
            if not content_data:
                continue

            # Create filename from path
            if page_path == "":
                filename = "index.txt"
            else:
                filename = page_path.replace('/', '_').rstrip('_') + ".txt"
            
            # Only save if content is substantial
            if len(content_data['content']) > 100:
                self.save_content(content_data, filename)
                logger.info(f"Saved {filename} ({len(content_data['content'])} chars)")
            else:
                logger.warning(f"Skipping {filename} - insufficient content")

        # Save final metadata
        self.save_metadata()
        logger.info(f"Processed {len(self.metadata['documents'])} pages total")
        return len(self.metadata['documents']) > 0

if __name__ == "__main__":
    downloader = PyWADocsDownloader()
    success = downloader.process_key_pages()
    if success:
        print("✅ PyWA documentation downloaded successfully!")
        print("Next step: Run 'python process_docs.py' to chunk the content")
    else:
        print("❌ Failed to download documentation")