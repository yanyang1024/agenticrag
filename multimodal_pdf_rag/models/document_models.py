from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
from enum import Enum
from dataclasses import dataclass, field

class ContentType(str, Enum):
    """Content type enumeration"""
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CODE = "code"
    TITLE = "title"
    PARAGRAPH = "paragraph"

class DocumentType(str, Enum):
    """Document type enumeration"""
    TECHNICAL = "technical"
    NEWS = "news"
    LEGAL = "legal"
    GENERAL = "general"

class ChunkType(str, Enum):
    """Chunk type enumeration"""
    PARENT = "parent"
    CHILD = "child"
    STANDALONE = "standalone"

@dataclass
class DocumentElement:
    """Base class for document elements"""
    content: str
    content_type: ContentType
    page_number: int
    position: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TextElement(DocumentElement):
    """Text element with additional properties"""
    content_type: ContentType = ContentType.TEXT
    language: Optional[str] = None
    font_info: Dict[str, Any] = field(default_factory=dict)

@dataclass
class TableElement(DocumentElement):
    """Table element with structured data"""
    content_type: ContentType = ContentType.TABLE
    table_data: List[List[str]] = field(default_factory=list)
    headers: List[str] = field(default_factory=list)
    rows: int = 0
    cols: int = 0
    is_simple: bool = True

@dataclass
class ImageElement(DocumentElement):
    """Image element with visual content"""
    content_type: ContentType = ContentType.IMAGE
    image_path: Optional[str] = None
    image_data: Optional[bytes] = None
    width: int = 0
    height: int = 0
    format: str = "unknown"
    caption: Optional[str] = None

@dataclass
class CodeElement(DocumentElement):
    """Code element with syntax highlighting"""
    content_type: ContentType = ContentType.CODE
    language: Optional[str] = None
    is_complete: bool = True

class DocumentChunk(BaseModel):
    """Document chunk with hierarchical relationships"""
    id: str
    content: str
    content_type: ContentType
    chunk_type: ChunkType
    parent_id: Optional[str] = None
    child_ids: List[str] = Field(default_factory=list)
    source_file: str
    page_number: int
    position: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    created_at: Optional[str] = None

class DocumentMetadata(BaseModel):
    """Document metadata"""
    filename: str
    file_path: str
    file_size: int
    document_type: DocumentType
    total_pages: int
    total_elements: int
    processing_time: float
    created_at: str
    updated_at: str

class SearchResult(BaseModel):
    """Search result with relevance scoring"""
    chunk_id: str
    content: str
    content_type: ContentType
    source_file: str
    page_number: int
    relevance_score: float
    parent_chunk: Optional[DocumentChunk] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class QueryRequest(BaseModel):
    """Query request model"""
    query: str
    content_types: List[ContentType] = Field(default_factory=lambda: [ContentType.TEXT])
    limit: int = 5
    include_images: bool = False
    include_tables: bool = False

class QueryResponse(BaseModel):
    """Query response model"""
    query: str
    results: List[SearchResult]
    total_results: int
    processing_time: float
    agent_response: Optional[str] = None

class ProcessingState(BaseModel):
    """Processing state for flows"""
    document_path: str
    document_type: Optional[DocumentType] = None
    elements: List[DocumentElement] = Field(default_factory=list)
    chunks: List[DocumentChunk] = Field(default_factory=list)
    parent_chunks: List[DocumentChunk] = Field(default_factory=list)
    child_chunks: List[DocumentChunk] = Field(default_factory=list)
    processing_stage: str = "initialized"
    error_message: Optional[str] = None
