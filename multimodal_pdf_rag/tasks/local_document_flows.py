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
from tools.local_multimodal_embedder import LocalMultimodalEmbedder
from tools.local_vector_database import LocalVectorDatabase
from agents.local_document_analysis_agents import LocalDocumentCrewManager

@dataclass
class LocalDocumentIngestionState:
    """State for local document ingestion flow"""
    file_path: str = ""
    document_metadata: Optional[DocumentMetadata] = None
    elements: List[DocumentElement] = field(default_factory=list)
    parent_chunks: List[DocumentChunk] = field(default_factory=list)
    child_chunks: List[DocumentChunk] = field(default_factory=list)
    processing_stage: str = "initialized"
    error_message: Optional[str] = None

@dataclass
class LocalQueryProcessingState:
    """State for local query processing flow"""
    query: str = ""
    query_embedding: Optional[List[float]] = None
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    agent_response: str = ""
    processing_time: float = 0.0
    error_message: Optional[str] = None

class LocalDocumentIngestionFlow(Flow):
    """CrewAI Flow for local document ingestion and processing"""
    
    def __init__(self):
        super().__init__()
        self.document_processor = DocumentProcessor()
        self.chunker = HierarchicalChunker()
        self.embedder = LocalMultimodalEmbedder()
        self.vector_db = LocalVectorDatabase()
    
    @start()
    def initialize_processing(self, file_path: str) -> LocalDocumentIngestionState:
        """Initialize document processing"""
        logger.info(f"Initializing local document processing for: {file_path}")
        
        try:
            # Validate file
            if not file_path or not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            
            return LocalDocumentIngestionState(
                file_path=file_path,
                processing_stage="initialized"
            )
            
        except Exception as e:
            logger.error(f"Error initializing processing: {e}")
            return LocalDocumentIngestionState(
                file_path=file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "initialized")
    def process_document(self, state: LocalDocumentIngestionState) -> LocalDocumentIngestionState:
        """Process document and extract elements"""
        logger.info(f"Processing document: {state.file_path}")
        
        try:
            # Process document
            elements, metadata = self.document_processor.process_document(state.file_path)
            
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                document_metadata=metadata,
                elements=elements,
                processing_stage="document_processed"
            )
            
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "document_processed")
    def create_hierarchical_chunks(self, state: LocalDocumentIngestionState) -> LocalDocumentIngestionState:
        """Create hierarchical chunks from document elements"""
        logger.info("Creating hierarchical chunks")
        
        try:
            # Create hierarchical chunks
            parent_chunks, child_chunks = self.chunker.create_hierarchical_chunks(
                state.elements, 
                state.file_path
            )
            
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=parent_chunks,
                child_chunks=child_chunks,
                processing_stage="chunks_created"
            )
            
        except Exception as e:
            logger.error(f"Error creating chunks: {e}")
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "chunks_created")
    def generate_embeddings(self, state: LocalDocumentIngestionState) -> LocalDocumentIngestionState:
        """Generate embeddings for all chunks"""
        logger.info("Generating embeddings for chunks")
        
        try:
            # Generate embeddings for parent chunks
            embedded_parent_chunks = self.embedder.batch_embed_chunks(state.parent_chunks)
            
            # Generate embeddings for child chunks
            embedded_child_chunks = self.embedder.batch_embed_chunks(state.child_chunks)
            
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=embedded_parent_chunks,
                child_chunks=embedded_child_chunks,
                processing_stage="embeddings_generated"
            )
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )
    
    @listen(lambda state: state.processing_stage == "embeddings_generated")
    def store_in_database(self, state: LocalDocumentIngestionState) -> LocalDocumentIngestionState:
        """Store chunks in local vector database"""
        logger.info("Storing chunks in local vector database")
        
        try:
            # Ensure collection exists
            self.vector_db.create_collection()
            
            # Store all chunks
            all_chunks = state.parent_chunks + state.child_chunks
            self.vector_db.insert_chunks(all_chunks)
            
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                document_metadata=state.document_metadata,
                elements=state.elements,
                parent_chunks=state.parent_chunks,
                child_chunks=state.child_chunks,
                processing_stage="completed"
            )
            
        except Exception as e:
            logger.error(f"Error storing in database: {e}")
            return LocalDocumentIngestionState(
                file_path=state.file_path,
                processing_stage="error",
                error_message=str(e)
            )

class LocalQueryProcessingFlow(Flow):
    """CrewAI Flow for local query processing and response generation"""
    
    def __init__(self):
        super().__init__()
        self.embedder = LocalMultimodalEmbedder()
        self.vector_db = LocalVectorDatabase()
        self.llm = LocalLLM()
        self.crew_manager = LocalDocumentCrewManager(self.vector_db, self.embedder, self.llm)
    
    @start()
    def initialize_query(self, query: str) -> LocalQueryProcessingState:
        """Initialize query processing"""
        logger.info(f"Initializing local query processing for: {query}")
        
        try:
            if not query or not query.strip():
                raise ValueError("Query cannot be empty")
            
            return LocalQueryProcessingState(
                query=query.strip(),
                processing_time=0.0
            )
            
        except Exception as e:
            logger.error(f"Error initializing query: {e}")
            return LocalQueryProcessingState(
                query=query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.query and not state.error_message)
    def generate_query_embedding(self, state: LocalQueryProcessingState) -> LocalQueryProcessingState:
        """Generate embedding for query"""
        logger.info("Generating query embedding")
        
        try:
            # Generate query embedding
            query_embedding = self.embedder.get_query_embedding(state.query)
            
            return LocalQueryProcessingState(
                query=state.query,
                query_embedding=query_embedding,
                processing_time=state.processing_time
            )
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            return LocalQueryProcessingState(
                query=state.query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.query_embedding is not None)
    def search_knowledge_base(self, state: LocalQueryProcessingState) -> LocalQueryProcessingState:
        """Search knowledge base for relevant information"""
        logger.info("Searching local knowledge base")
        
        try:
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
            
            return LocalQueryProcessingState(
                query=state.query,
                query_embedding=state.query_embedding,
                search_results=results_dict,
                processing_time=state.processing_time
            )
            
        except Exception as e:
            logger.error(f"Error searching knowledge base: {e}")
            return LocalQueryProcessingState(
                query=state.query,
                error_message=str(e)
            )
    
    @listen(lambda state: state.search_results)
    def generate_agent_response(self, state: LocalQueryProcessingState) -> LocalQueryProcessingState:
        """Generate response using local CrewAI agents"""
        logger.info("Generating local agent response")
        
        try:
            import time
            start_time = time.time()
            
            # Determine if multimodal analysis is needed
            content_types = [result["content_type"] for result in state.search_results]
            multimodal = any(ct in ["table", "image"] for ct in content_types)
            
            # Generate response using appropriate crew
            agent_response = self.crew_manager.execute_query(state.query, multimodal=multimodal)
            
            processing_time = time.time() - start_time
            
            return LocalQueryProcessingState(
                query=state.query,
                query_embedding=state.query_embedding,
                search_results=state.search_results,
                agent_response=agent_response,
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error generating agent response: {e}")
            return LocalQueryProcessingState(
                query=state.query,
                search_results=state.search_results,
                error_message=str(e)
            )

# Import required modules
import os
from tools.local_llm import LocalLLM
