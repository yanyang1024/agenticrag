import os
import re
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

import fitz  # PyMuPDF
from PIL import Image
import pdfplumber
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

from models.document_models import (
    DocumentElement, TextElement, TableElement, ImageElement, 
    CodeElement, ContentType, DocumentType, DocumentMetadata
)
from config.config import config

class DocumentProcessor:
    """Advanced document processor for PDF files with multimodal support"""
    
    def __init__(self):
        self.supported_formats = {'.pdf'}
        self.code_patterns = [
            r'```[\s\S]*?```',  # Markdown code blocks
            r'<code>[\s\S]*?</code>',  # HTML code blocks
            r'def\s+\w+\(',  # Python functions
            r'class\s+\w+',  # Python classes
            r'import\s+\w+',  # Python imports
        ]
        
    def detect_document_type(self, text_sample: str) -> DocumentType:
        """Detect document type based on content analysis"""
        sample = text_sample[:5000]  # Analyze first 5000 characters
        
        # Technical document indicators
        if any(indicator in sample.lower() for indicator in [
            'api', 'function', 'method', 'class', 'import', 'def ',
            'configuration', 'setup', 'installation', 'tutorial'
        ]):
            return DocumentType.TECHNICAL
            
        # Legal document indicators
        if any(indicator in sample.lower() for indicator in [
            'article', 'section', 'clause', 'whereas', 'hereby',
            'agreement', 'contract', 'terms', 'conditions'
        ]):
            return DocumentType.LEGAL
            
        # News article indicators
        if any(indicator in sample.lower() for indicator in [
            'breaking', 'reported', 'according to', 'sources say',
            'published', 'journalist', 'correspondent'
        ]):
            return DocumentType.NEWS
            
        return DocumentType.GENERAL
    
    def extract_code_blocks(self, text: str) -> List[Tuple[str, str]]:
        """Extract and protect code blocks from text"""
        code_blocks = []
        
        for pattern in self.code_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.DOTALL)
            for match in matches:
                code_content = match.group(0)
                placeholder = f"__CODE_BLOCK_{len(code_blocks)}__"
                code_blocks.append((placeholder, code_content))
                text = text.replace(code_content, placeholder)
        
        return code_blocks, text
    
    def restore_code_blocks(self, text: str, code_blocks: List[Tuple[str, str]]) -> str:
        """Restore code blocks in text"""
        for placeholder, code_content in code_blocks:
            text = text.replace(placeholder, code_content)
        return text
    
    def process_pdf_with_unstructured(self, file_path: str) -> List[DocumentElement]:
        """Process PDF using Unstructured library for better structure detection"""
        logger.info(f"Processing PDF with Unstructured: {file_path}")
        
        try:
            # Use fast strategy for initial processing
            elements = partition_pdf(
                file_path,
                strategy="fast",
                infer_table_structure=True,
                include_page_breaks=True,
                chunking_strategy="by_title",
                max_characters=config.PARENT_CHUNK_SIZE,
                combine_text_under_n_chars=100
            )
            
            document_elements = []
            current_page = 1
            
            for element in elements:
                # Handle page breaks
                if hasattr(element, 'metadata') and element.metadata.page_number:
                    current_page = element.metadata.page_number
                
                # Process different element types
                if element.category == "Table":
                    table_element = self._process_table_element(element, current_page)
                    if table_element:
                        document_elements.append(table_element)
                        
                elif element.category == "Image":
                    image_element = self._process_image_element(element, current_page, file_path)
                    if image_element:
                        document_elements.append(image_element)
                        
                elif element.category in ["Title", "Header"]:
                    text_element = TextElement(
                        content=str(element),
                        content_type=ContentType.TITLE,
                        page_number=current_page,
                        metadata={"category": element.category}
                    )
                    document_elements.append(text_element)
                    
                elif element.category == "NarrativeText":
                    text_element = TextElement(
                        content=str(element),
                        content_type=ContentType.TEXT,
                        page_number=current_page,
                        metadata={"category": element.category}
                    )
                    document_elements.append(text_element)
                    
                else:
                    # Handle other text content
                    text_element = TextElement(
                        content=str(element),
                        content_type=ContentType.TEXT,
                        page_number=current_page,
                        metadata={"category": element.category}
                    )
                    document_elements.append(text_element)
            
            logger.info(f"Extracted {len(document_elements)} elements from PDF")
            return document_elements
            
        except Exception as e:
            logger.error(f"Error processing PDF with Unstructured: {e}")
            return self._fallback_pdf_processing(file_path)
    
    def _process_table_element(self, element, page_number: int) -> Optional[TableElement]:
        """Process table element from Unstructured"""
        try:
            # Extract table data if available
            table_data = []
            headers = []
            
            if hasattr(element, 'metadata') and element.metadata.text_as_html:
                # Parse HTML table
                import pandas as pd
                from io import StringIO
                
                df = pd.read_html(StringIO(element.metadata.text_as_html))[0]
                table_data = df.values.tolist()
                headers = df.columns.tolist()
            
            # Determine if table is simple
            is_simple = len(table_data) <= config.MAX_TABLE_ROWS and len(headers) <= config.MAX_TABLE_COLS
            
            return TableElement(
                content=str(element),
                content_type=ContentType.TABLE,
                page_number=page_number,
                table_data=table_data,
                headers=headers,
                rows=len(table_data),
                cols=len(headers),
                is_simple=is_simple,
                metadata={"source": "unstructured"}
            )
            
        except Exception as e:
            logger.error(f"Error processing table element: {e}")
            return None
    
    def _process_image_element(self, element, page_number: int, file_path: str) -> Optional[ImageElement]:
        """Process image element from Unstructured"""
        try:
            # Extract image if possible
            image_path = None
            if hasattr(element, 'metadata') and element.metadata.image_path:
                image_path = element.metadata.image_path
            
            return ImageElement(
                content=str(element),
                content_type=ContentType.IMAGE,
                page_number=page_number,
                image_path=image_path,
                metadata={"source": "unstructured"}
            )
            
        except Exception as e:
            logger.error(f"Error processing image element: {e}")
            return None
    
    def _fallback_pdf_processing(self, file_path: str) -> List[DocumentElement]:
        """Fallback PDF processing using PyMuPDF"""
        logger.info(f"Using fallback PDF processing for: {file_path}")
        
        document_elements = []
        
        try:
            doc = fitz.open(file_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Extract text
                text = page.get_text()
                if text.strip():
                    text_element = TextElement(
                        content=text,
                        content_type=ContentType.TEXT,
                        page_number=page_num + 1,
                        metadata={"source": "pymupdf"}
                    )
                    document_elements.append(text_element)
                
                # Extract images
                image_list = page.get_images()
                for img_index, img in enumerate(image_list):
                    try:
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            image_path = f"{config.OUTPUT_DIR}/images/page_{page_num+1}_img_{img_index}.png"
                            os.makedirs(os.path.dirname(image_path), exist_ok=True)
                            pix.save(image_path)
                            
                            image_element = ImageElement(
                                content=f"Image on page {page_num + 1}",
                                content_type=ContentType.IMAGE,
                                page_number=page_num + 1,
                                image_path=image_path,
                                width=pix.width,
                                height=pix.height,
                                format="png",
                                metadata={"source": "pymupdf"}
                            )
                            document_elements.append(image_element)
                        
                        pix = None
                    except Exception as e:
                        logger.error(f"Error extracting image: {e}")
                        continue
            
            doc.close()
            logger.info(f"Fallback processing extracted {len(document_elements)} elements")
            return document_elements
            
        except Exception as e:
            logger.error(f"Error in fallback PDF processing: {e}")
            return []
    
    def process_document(self, file_path: str) -> Tuple[List[DocumentElement], DocumentMetadata]:
        """Main document processing method"""
        logger.info(f"Processing document: {file_path}")
        
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        if file_path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        # Get file metadata
        file_size = file_path.stat().st_size
        
        # Process document
        start_time = time.time()
        elements = self.process_pdf_with_unstructured(str(file_path))
        processing_time = time.time() - start_time
        
        # Detect document type
        sample_text = " ".join([elem.content for elem in elements[:5]])
        document_type = self.detect_document_type(sample_text)
        
        # Create metadata
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path),
            file_size=file_size,
            document_type=document_type,
            total_pages=max([elem.page_number for elem in elements], default=0),
            total_elements=len(elements),
            processing_time=processing_time,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
        
        logger.info(f"Document processing completed: {len(elements)} elements, type: {document_type}")
        return elements, metadata

# Import time and datetime at the top
import time
from datetime import datetime
