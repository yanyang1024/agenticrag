import re
import uuid
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger

from models.document_models import (
    DocumentElement, DocumentChunk, ContentType, ChunkType, 
    DocumentType, TextElement, TableElement, ImageElement
)
from config.config import config

class HierarchicalChunker:
    """Hierarchical chunker implementing Parent-Child relationships"""
    
    def __init__(self):
        # Separators ordered by priority (from ref_info.py)
        self.separators = [
            "\n\n",  # Paragraph boundary - natural
            "。\n",  # Chinese sentence - line break
            ".\n",   # English sentence - line break
            "。",    # Chinese period
            ".",     # English period
            "；",    # Chinese semicolon
            ";",     # English semicolon
            "，",    # Chinese comma
            ",",     # English comma
        ]
        
        # Document type specific chunk sizes
        self.chunk_configs = config.CHUNK_CONFIGS
        
    def detect_document_type(self, elements: List[DocumentElement]) -> DocumentType:
        """Detect document type from elements"""
        sample_text = ""
        for element in elements[:5]:
            if hasattr(element, 'content'):
                sample_text += element.content + " "
        
        sample = sample_text[:5000]
        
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
    
    def struct_aware_chunk(self, text: str, base_size: int = 500, max_size: int = 1000) -> List[str]:
        """Structure-aware chunking based on ref_info.py"""
        chunks = []
        current_chunk = ""
        
        for separator in self.separators:
            if separator in text:
                parts = text.split(separator)
                for part in parts:
                    if len(current_chunk) + len(part) + len(separator) <= max_size:
                        current_chunk += part + separator
                    else:
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        current_chunk = part + separator
                break
        
        # Add remaining chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def protect_code_blocks(self, text: str) -> Tuple[str, List[Tuple[str, str]]]:
        """Protect code blocks from being split"""
        code_blocks = []
        code_patterns = [
            r'```[\s\S]*?```',  # Markdown code blocks
            r'<code>[\s\S]*?</code>',  # HTML code blocks
            r'def\s+\w+\([\s\S]*?(?=\n\w|\n\n|\Z)',  # Python functions
            r'class\s+\w+[\s\S]*?(?=\n\w|\n\n|\Z)',  # Python classes
        ]
        
        for pattern in code_patterns:
            matches = re.finditer(pattern, text, re.MULTILINE | re.DOTALL)
            for match in matches:
                code_content = match.group(0)
                placeholder = f"__CODE_BLOCK_{len(code_blocks)}__"
                code_blocks.append((placeholder, code_content))
                text = text.replace(code_content, placeholder)
        
        return text, code_blocks
    
    def restore_code_blocks(self, text: str, code_blocks: List[Tuple[str, str]]) -> str:
        """Restore code blocks in text"""
        for placeholder, code_content in code_blocks:
            text = text.replace(placeholder, code_content)
        return text
    
    def create_parent_chunks(self, elements: List[DocumentElement], document_type: DocumentType) -> List[DocumentChunk]:
        """Create parent chunks with larger size for context preservation"""
        parent_chunks = []
        chunk_config = self.chunk_configs.get(document_type.value, self.chunk_configs["general"])
        parent_size = config.PARENT_CHUNK_SIZE
        
        current_chunk_content = ""
        current_elements = []
        current_page = 1
        
        for element in elements:
            # Handle different content types
            if element.content_type == ContentType.TABLE:
                # Tables as standalone parent chunks
                if current_chunk_content.strip():
                    parent_chunk = self._create_chunk(
                        content=current_chunk_content,
                        content_type=ContentType.TEXT,
                        chunk_type=ChunkType.PARENT,
                        page_number=current_page,
                        source_file=element.metadata.get('source_file', ''),
                        elements=current_elements
                    )
                    parent_chunks.append(parent_chunk)
                    current_chunk_content = ""
                    current_elements = []
                
                # Create table chunk
                table_chunk = self._create_chunk(
                    content=element.content,
                    content_type=ContentType.TABLE,
                    chunk_type=ChunkType.STANDALONE,
                    page_number=element.page_number,
                    source_file=element.metadata.get('source_file', ''),
                    elements=[element]
                )
                parent_chunks.append(table_chunk)
                
            elif element.content_type == ContentType.IMAGE:
                # Images as standalone parent chunks
                if current_chunk_content.strip():
                    parent_chunk = self._create_chunk(
                        content=current_chunk_content,
                        content_type=ContentType.TEXT,
                        chunk_type=ChunkType.PARENT,
                        page_number=current_page,
                        source_file=element.metadata.get('source_file', ''),
                        elements=current_elements
                    )
                    parent_chunks.append(parent_chunk)
                    current_chunk_content = ""
                    current_elements = []
                
                # Create image chunk
                image_chunk = self._create_chunk(
                    content=element.content,
                    content_type=ContentType.IMAGE,
                    chunk_type=ChunkType.STANDALONE,
                    page_number=element.page_number,
                    source_file=element.metadata.get('source_file', ''),
                    elements=[element]
                )
                parent_chunks.append(image_chunk)
                
            else:
                # Text content
                if len(current_chunk_content) + len(element.content) > parent_size:
                    # Create parent chunk
                    if current_chunk_content.strip():
                        parent_chunk = self._create_chunk(
                            content=current_chunk_content,
                            content_type=ContentType.TEXT,
                            chunk_type=ChunkType.PARENT,
                            page_number=current_page,
                            source_file=element.metadata.get('source_file', ''),
                            elements=current_elements
                        )
                        parent_chunks.append(parent_chunk)
                    
                    current_chunk_content = element.content
                    current_elements = [element]
                    current_page = element.page_number
                else:
                    current_chunk_content += "\n" + element.content
                    current_elements.append(element)
                    current_page = element.page_number
        
        # Add final chunk
        if current_chunk_content.strip():
            parent_chunk = self._create_chunk(
                content=current_chunk_content,
                content_type=ContentType.TEXT,
                chunk_type=ChunkType.PARENT,
                page_number=current_page,
                source_file=elements[0].metadata.get('source_file', '') if elements else '',
                elements=current_elements
            )
            parent_chunks.append(parent_chunk)
        
        return parent_chunks
    
    def create_child_chunks(self, parent_chunk: DocumentChunk, document_type: DocumentType) -> List[DocumentChunk]:
        """Create child chunks from parent chunk for better retrieval precision"""
        child_chunks = []
        chunk_config = self.chunk_configs.get(document_type.value, self.chunk_configs["general"])
        child_size = config.CHILD_CHUNK_SIZE
        
        # Protect code blocks
        protected_text, code_blocks = self.protect_code_blocks(parent_chunk.content)
        
        # Structure-aware chunking
        text_chunks = self.struct_aware_chunk(protected_text, child_size, child_size * 2)
        
        for i, chunk_text in enumerate(text_chunks):
            # Restore code blocks
            chunk_text = self.restore_code_blocks(chunk_text, code_blocks)
            
            if chunk_text.strip():
                child_chunk = DocumentChunk(
                    id=str(uuid.uuid4()),
                    content=chunk_text,
                    content_type=parent_chunk.content_type,
                    chunk_type=ChunkType.CHILD,
                    parent_id=parent_chunk.id,
                    child_ids=[],
                    source_file=parent_chunk.source_file,
                    page_number=parent_chunk.page_number,
                    position=parent_chunk.position,
                    metadata={
                        **parent_chunk.metadata,
                        "child_index": i,
                        "total_children": len(text_chunks)
                    }
                )
                child_chunks.append(child_chunk)
        
        return child_chunks
    
    def _create_chunk(self, content: str, content_type: ContentType, chunk_type: ChunkType, 
                     page_number: int, source_file: str, elements: List[DocumentElement]) -> DocumentChunk:
        """Create a document chunk"""
        return DocumentChunk(
            id=str(uuid.uuid4()),
            content=content,
            content_type=content_type,
            chunk_type=chunk_type,
            parent_id=None,
            child_ids=[],
            source_file=source_file,
            page_number=page_number,
            position={},
            metadata={
                "elements_count": len(elements),
                "content_length": len(content),
                "created_at": datetime.now().isoformat()
            }
        )
    
    def create_hierarchical_chunks(self, elements: List[DocumentElement], source_file: str) -> Tuple[List[DocumentChunk], List[DocumentChunk]]:
        """Create hierarchical chunks with parent-child relationships"""
        logger.info(f"Creating hierarchical chunks for {len(elements)} elements")
        
        # Add source file to element metadata
        for element in elements:
            element.metadata['source_file'] = source_file
        
        # Detect document type
        document_type = self.detect_document_type(elements)
        logger.info(f"Detected document type: {document_type}")
        
        # Create parent chunks
        parent_chunks = self.create_parent_chunks(elements, document_type)
        logger.info(f"Created {len(parent_chunks)} parent chunks")
        
        # Create child chunks for text parent chunks
        all_child_chunks = []
        for parent_chunk in parent_chunks:
            if parent_chunk.content_type == ContentType.TEXT and parent_chunk.chunk_type == ChunkType.PARENT:
                child_chunks = self.create_child_chunks(parent_chunk, document_type)
                parent_chunk.child_ids = [child.id for child in child_chunks]
                all_child_chunks.extend(child_chunks)
        
        logger.info(f"Created {len(all_child_chunks)} child chunks")
        return parent_chunks, all_child_chunks

# Import datetime
from datetime import datetime
