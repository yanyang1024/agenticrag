from typing import List, Dict, Any, Optional
from loguru import logger
from crewai.flow.flow import Flow, start, listen
from dataclasses import dataclass, field

from models.document_models import (
    ProcessingState, DocumentElement, DocumentChunk, 
    DocumentMetadata, QueryRequest, QueryResponse
)
from tools.document_processor import DocumentProcessor
from tools.hierarchical_chunker import HierarchicalChunker
from tools.multimodal_embedder import MultimodalEmbedder
from tools.vector_database import VectorDatabase
from agents.document_analysis_agents import DocumentCrewManager

@dataclass
class DocumentIngestionState:
    """State for document ingestion flow"""
    file_path: str = ""
    document_metadata: Optional[DocumentMetadata] = None
    elements: List[DocumentElement] = field(default_factory=list)
    parent_chunks: List[DocumentChunk] = field(default_factory=list)
    child_chunks: List[DocumentChunk] = field(default_factory=list)
    processing_stage: str = "initialized"
    error_message: Optional[str] = None

@dataclass
class QueryProcessingState:
    """State for query processing flow"""
    query: str = ""
    query_embedding: Optional[List[float]] = None
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    agent_response: str = ""
    processing_time: float = 0.0
    error_message: Optional[str] = None

class DocumentIngestionFlow(Flow):
    """CrewAI Flow for document ingestion and processing"""
    
    def __init__(self):
        super().__init__()
        self.document_processor = DocumentProcessor()
        self.chunker = HierarchicalChunker()
        self.embedder = MultimodalEmbedder()
        self.vector_db = VectorDatabase()
    
    @start()
    def initialize_processing(self, file_path: str) -> DocumentIngestionState:
        """Initialize document processing"""
        logger.info(f"Initializing document processing for: {file_path}")
        
        try:
            # Validate file
            if not file_path or not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            return DocumentIngestionState(
                file_path=file_path,
                processing_stage="initialized"
            )
            
        except Exception as e:
            logger.error(f"Error initializing processing: {e}")
            return DocumentIngestionState(
                file_path=file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "initialized")
    def process_document(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """Process document and extract elements"""
        logger.info(f"Processing document: {state.file_path}")
        
        try:
            # Process document
            elements, metadata = self.document_processor.process_document(state.file_path)
            
            return DocumentIngestionState(
                file_path=state.file_path,
                document_metadata=metadata,
                elements=elements,
                processing_stage="document_processed"
            )
            
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            return DocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "document_processed")
    def create_hierarchical_chunks(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """Create hierarchical chunks from document elements"""
        logger.info("Creating hierarchical chunks")
        
        try:
            # Create hierarchical chunks
            parent_chunks, child_chunks = self.chunker.create_hierarchical_chunks(
                state.elements, 
                state.file_path
            )
            
            return DocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=parent_chunks,
                child_chunks=child_chunks,
                processing_stage="chunks_created"
            )
            
        except Exception as e:
            logger.error(f"Error creating chunks: {e}")
            return DocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "chunks_created")
    def generate_embeddings(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """Generate embeddings for all chunks"""
        logger.info("Generating embeddings for chunks")
        
        try:
            # Generate embeddings for parent chunks
            embedded_parent_chunks = self.embedder.batch_embed_chunks(state.parent_chunks)
            
            # Generate embeddings for child chunks
            embedded_child_chunks = self.embedder.batch_embed_chunks(state.child_chunks)
            
            return DocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=embedded_parent_chunks,
                child_chunks=embedded_child_chunks,
                processing_stage="embeddings_generated"
            )
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return DocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "embeddings_generated")
    def store_in_database(self, state: DocumentIngestionState) -> DocumentIngestionState:
        """Store chunks in vector database"""
        logger.info("Storing chunks in vector database")
        
        try:
            # Ensure collection exists
            self.vector_db.create_collection()
            self.vector_db.load_collection()
            
            # Store all chunks
            all_chunks = state.parent_chunks + state.child_chunks
            self.vector_db.insert_chunks(all_chunks)
            
            return DocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=state.parent_chunks,
                child_chunks=state.child_chunks,
                processing_stage="completed"
            )
            
        except Exception as e:
            logger.error(f"Error storing in database: {e}")
            return DocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )

class QueryProcessingFlow(Flow):
    """CrewAI Flow for query processing and response generation"""
    
    def __init__(self):
        super().__init__()
        self.embedder = MultimodalEmbedder()
        self.vector_db = VectorDatabase()
        self.crew_manager = DocumentCrewManager(self.vector_db, self.embedder)
    
    @start()
    def initialize_query(self, query: str) -> QueryProcessingState:
        """Initialize query processing"""
        logger.info(f"Initializing query processing for: {query}")
        
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty")
            
            return QueryProcessingState(
                query=query.strip(),
                processing_time=0.0
            )
            
        except Exception as e:
            logger.error(f"Error initializing query: {e}")
            return QueryProcessingState(
                query=query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.query and not state.error_message)
    def generate_query_embedding(self, state: QueryProcessingState) -> QueryProcessingState:
        """Generate embedding for query"""
        logger.info("Generating query embedding")
        
        try:
            # Generate query embedding
            query_embedding = self.embedder.get_query_embedding(state.query)
            
            return QueryProcessingState(
                query=state.query,
                query_embedding=query_embedding,
                processing_time=state.processing_time
            )
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return QueryProcessingState(
                query=state.query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.query_embedding is not None)
    def search_knowledge_base(self, state: QueryProcessingState) -> QueryProcessingState:
        """Search knowledge base for relevant information"""
        logger.info("Searching knowledge base")
        
        try:
            # Load collection if needed
            self.vector_db.load_collection()
            
            # Search for relevant chunks
            search_results = self.vector_db.search(
                query_embedding=state.query_embedding,
                limit=10
            )
            
            # Convert to dict format for state
            results_dict = []
            for result in search_results:
                results_dict.append({
                    "chunk_id": result.chunk_id,
                    "content": result.content,
                    "content_type": result.content_type.value,
                    "source_file": result.source_file,
                    "page_number": result.page_number,
                    "relevance_score": result.relevance_score,
                    "metadata": result.metadata
                })
            
            return QueryProcessingState(
                query=state.query,
                query_embedding=state.query_embedding,
                search_results=results_dict,
                processing_time=state.processing_time
            )
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {e}")
            return QueryProcessingState(
                query=state.query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.search_results)
    def generate_agent_response(self, state: QueryProcessingState) -> QueryProcessingState:
        """Generate response using CrewAI agents"""
        logger.info("Generating agent response")
        
        try:
            import time
            start_time = time.time()
            
            # Determine if multimodal analysis is needed
            content_types = [result["content_type"] for result in state.search_results]
            multimodal = any(ct in ["table", "image"] for ct in content_types)
            
            # Generate response using appropriate crew
            agent_response = self.crew_manager.execute_query(state.query, multimodal=multimodal)
            
            processing_time = time.time() - start_time
            
            return QueryProcessingState(
                query=state.query,
                query_embedding=state.query_embedding,
                search_results=state.search_results,
                agent_response=agent_response,
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error generating agent response: {e}")
            return QueryProcessingState(
                query=state.query,
                search_results=state.search_results,
                error_message=str(e)
            )

# Import os at the top
import os
