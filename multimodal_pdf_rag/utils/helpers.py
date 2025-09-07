"""
Utility functions for the Multimodal PDF RAG system
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger

def ensure_directory(path: str) -> None:
    """Ensure directory exists, create if it doesn't"""
    Path(path).mkdir(parents=True, exist_ok=True)

def get_file_hash(file_path: str) -> str:
    """Get MD5 hash of file for change detection"""
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        logger.error(f"Error computing file hash: {e}")
        return ""

def save_processing_log(file_path: str, log_data: Dict[str, Any]) -> None:
    """Save processing log to file"""
    try:
        log_file = f"{file_path}.processing_log.json"
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Processing log saved: {log_file}")
    except Exception as e:
        logger.error(f"Error saving processing log: {e}")

def load_processing_log(file_path: str) -> Optional[Dict[str, Any]]:
    """Load processing log from file"""
    try:
        log_file = f"{file_path}.processing_log.json"
        if os.path.exists(log_file):
            with open(log_file, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Error loading processing log: {e}")
    return None

def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format"""
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"

def clean_text(text: str) -> str:
    """Clean and normalize text"""
    import re
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
    
    return text.strip()

def extract_metadata_from_filename(filename: str) -> Dict[str, str]:
    """Extract metadata from filename"""
    metadata = {}
    
    # Extract file extension
    metadata['extension'] = Path(filename).suffix.lower()
    
    # Extract base name
    metadata['basename'] = Path(filename).stem
    
    # Try to extract date from filename (common patterns)
    import re
    date_patterns = [
        r'(\d{4}-\d{2}-\d{2})',  # YYYY-MM-DD
        r'(\d{4}_\d{2}_\d{2})',  # YYYY_MM_DD
        r'(\d{4}\d{2}\d{2})',    # YYYYMMDD
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, filename)
        if match:
            metadata['date'] = match.group(1)
            break
    
    return metadata

def validate_pdf_file(file_path: str) -> bool:
    """Validate if file is a valid PDF"""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(file_path)
        page_count = len(doc)
        doc.close()
        return page_count > 0
    except Exception as e:
        logger.error(f"Error validating PDF {file_path}: {e}")
        return False

def get_document_info(file_path: str) -> Dict[str, Any]:
    """Get basic information about a document"""
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            return {"error": "File not found"}
        
        info = {
            "filename": file_path.name,
            "file_size": file_path.stat().st_size,
            "file_size_formatted": format_file_size(file_path.stat().st_size),
            "file_hash": get_file_hash(str(file_path)),
            "is_valid_pdf": validate_pdf_file(str(file_path)) if file_path.suffix.lower() == '.pdf' else None
        }
        
        # Add metadata from filename
        info.update(extract_metadata_from_filename(file_path.name))
        
        return info
        
    except Exception as e:
        logger.error(f"Error getting document info: {e}")
        return {"error": str(e)}

def batch_process_files(file_paths: List[str], process_func, batch_size: int = 5) -> List[Any]:
    """Process files in batches"""
    results = []
    
    for i in range(0, len(file_paths), batch_size):
        batch = file_paths[i:i + batch_size]
        logger.info(f"Processing batch {i//batch_size + 1}/{(len(file_paths)-1)//batch_size + 1}")
        
        batch_results = []
        for file_path in batch:
            try:
                result = process_func(file_path)
                batch_results.append(result)
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                batch_results.append({"error": str(e), "file_path": file_path})
        
        results.extend(batch_results)
    
    return results
