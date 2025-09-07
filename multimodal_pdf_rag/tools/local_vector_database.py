import os
import uuid
from typing import List, Dict, Any, Optional
from loguru import logger
import chromadb
from chromadb.config import Settings

from models.document_models import DocumentChunk, SearchResult, ContentType
from config.config import config

class LocalVectorDatabase:
    """Local vector database manager using ChromaDB"""
    
    def __init__(self):
        self.client = None
        self.collection = None
        self.collection_name = config.COLLECTION_NAME
        self.persist_directory = config.CHROMA_PERSIST_DIRECTORY
    
    def connect(self):
        """Connect to ChromaDB"""
        try:
            # Ensure persist directory exists
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            logger.info(f"Connected to ChromaDB at {self.persist_directory}")
            
        except Exception as e:
            logger.error(f"Failed to connect to ChromaDB: {e}")
            raise
    
    def create_collection(self):
        """Create or get collection"""
        try:
            self.connect()
            
            # Check if collection exists
            try:
                self.collection = self.client.get_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} already exists")
            except ValueError:
                # Collection doesn't exist, create it
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Multimodal PDF RAG collection"}
                )
                logger.info(f"Created collection {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def insert_chunks(self, chunks: List[DocumentChunk]):
        """Insert chunks into vector database"""
        try:
            if not chunks:
                logger.warning("No chunks to insert")
                return
            
            # Prepare data for insertion
            ids = []
            documents = []
            metadatas = []
            embeddings = []
            
            for chunk in chunks:
                if chunk.embedding is not None:
                    ids.append(chunk.id)
                    documents.append(chunk.content)
                    metadatas.append({
                        "content_type": chunk.content_type.value,
                        "chunk_type": chunk.chunk_type.value,
                        "parent_id": chunk.parent_id or "",
                        "child_ids": ",".join(chunk.child_ids),
                        "source_file": chunk.source_file,
                        "page_number": chunk.page_number,
                        "metadata": str(chunk.metadata)
                    })
                    embeddings.append(chunk.embedding)
            
            if ids:
                # Insert data into collection
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    metadatas=metadatas,
                    embeddings=embeddings
                )
                
                logger.info(f"Inserted {len(ids)} chunks into vector database")
            
        except Exception as e:
            logger.error(f"Error inserting chunks: {e}")
            raise
    
    def search(self, query_embedding: List[float], limit: int = 5, 
               content_types: Optional[List[ContentType]] = None) -> List[SearchResult]:
        """Search vector database"""
        try:
            if not query_embedding:
                logger.error("Query embedding is empty")
                return []
            
            # Build where clause for content types
            where_clause = None
            if content_types:
                where_clause = {
                    "content_type": {"$in": [ct.value for ct in content_types]}
                }
            
            # Perform search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=limit,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            
            # Convert results to SearchResult objects
            search_results = []
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0]
                )):
                    # Convert distance to similarity score (ChromaDB uses cosine distance)
                    similarity_score = 1 - distance
                    
                    result = SearchResult(
                        chunk_id=results['ids'][0][i],
                        content=doc,
                        content_type=ContentType(metadata['content_type']),
                        source_file=metadata['source_file'],
                        page_number=metadata['page_number'],
                        relevance_score=similarity_score,
                        metadata=eval(metadata['metadata']) if metadata['metadata'] else {}
                    )
                    search_results.append(result)
            
            logger.info(f"Found {len(search_results)} search results")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching vector database: {e}")
            return []
    
    def get_parent_chunk(self, parent_id: str) -> Optional[DocumentChunk]:
        """Get parent chunk by ID"""
        try:
            results = self.collection.get(
                ids=[parent_id],
                include=["documents", "metadatas"]
            )
            
            if results['documents']:
                metadata = results['metadatas'][0]
                return DocumentChunk(
                    id=results['ids'][0],
                    content=results['documents'][0],
                    content_type=ContentType(metadata['content_type']),
                    chunk_type=metadata['chunk_type'],
                    parent_id=metadata['parent_id'] or None,
                    child_ids=metadata['child_ids'].split(",") if metadata['child_ids'] else [],
                    source_file=metadata['source_file'],
                    page_number=metadata['page_number'],
                    metadata=eval(metadata['metadata']) if metadata['metadata'] else {}
                )
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting parent chunk: {e}")
            return None
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            if self.collection is None:
                return {}
            
            count = self.collection.count()
            return {
                "row_count": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory,
                "status": "ready" if count > 0 else "empty"
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {}
    
    def delete_collection(self):
        """Delete collection"""
        try:
            if self.client:
                self.client.delete_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} deleted")
            else:
                logger.info(f"Collection {self.collection_name} does not exist")
                
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise
    
    def reset_collection(self):
        """Reset collection (delete and recreate)"""
        try:
            self.delete_collection()
            self.create_collection()
            logger.info(f"Collection {self.collection_name} reset successfully")
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            raise
    
    def close(self):
        """Close database connection"""
        try:
            # ChromaDB persistent client doesn't need explicit closing
            self.client = None
            self.collection = None
            logger.info("Database connection closed")
        except Exception as e:
            logger.error(f"Error closing database connection: {e}")
