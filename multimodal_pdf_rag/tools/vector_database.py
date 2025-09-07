import uuid
from typing import List, Dict, Any, Optional
from loguru import logger
from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility

from models.document_models import DocumentChunk, SearchResult, ContentType
from config.config import config

class VectorDatabase:
    """Vector database manager for Milvus"""
    
    def __init__(self):
        self.connection = None
        self.collection = None
        self.collection_name = config.COLLECTION_NAME
    
    def connect(self):
        """Connect to Milvus database"""
        try:
            if self.connection is None:
                self.connection = connections.connect(
                    host=config.MILVUS_HOST,
                    port=config.MILVUS_PORT
                )
                logger.info("Connected to Milvus database")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise
    
    def create_collection(self):
        """Create collection with schema"""
        try:
            self.connect()
            
            # Check if collection exists
            if utility.has_collection(self.collection_name):
                logger.info(f"Collection {self.collection_name} already exists")
                self.collection = Collection(self.collection_name)
                return
            
            # Define schema
            fields = [
                FieldSchema("id", DataType.VARCHAR, is_primary=True, max_length=100),
                FieldSchema("content", DataType.VARCHAR, max_length=65535),
                FieldSchema("content_type", DataType.VARCHAR, max_length=50),
                FieldSchema("chunk_type", DataType.VARCHAR, max_length=20),
                FieldSchema("parent_id", DataType.VARCHAR, max_length=100),
                FieldSchema("child_ids", DataType.VARCHAR, max_length=1000),
                FieldSchema("source_file", DataType.VARCHAR, max_length=255),
                FieldSchema("page_number", DataType.INT64),
                FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=config.EMBEDDING_DIM),
                FieldSchema("metadata", DataType.VARCHAR, max_length=10000)
            ]
            
            schema = CollectionSchema(
                fields, 
                f"Multimodal PDF RAG collection for {self.collection_name}"
            )
            
            # Create collection
            self.collection = Collection(self.collection_name, schema)
            
            # Create index
            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 1024}
            }
            self.collection.create_index("embedding", index_params)
            
            logger.info(f"Collection {self.collection_name} created successfully")
            
        except Exception as e:
            logger.error(f"Error creating collection: {e}")
            raise
    
    def load_collection(self):
        """Load collection into memory"""
        try:
            if self.collection is None:
                self.collection = Collection(self.collection_name)
            
            self.collection.load()
            logger.info(f"Collection {self.collection_name} loaded")
            
        except Exception as e:
            logger.error(f"Error loading collection: {e}")
            raise
    
    def insert_chunks(self, chunks: List[DocumentChunk]):
        """Insert chunks into vector database"""
        try:
            if not chunks:
                logger.warning("No chunks to insert")
                return
            
            # Prepare data for insertion
            data = [
                [chunk.id for chunk in chunks],
                [chunk.content for chunk in chunks],
                [chunk.content_type.value for chunk in chunks],
                [chunk.chunk_type.value for chunk in chunks],
                [chunk.parent_id or "" for chunk in chunks],
                [",".join(chunk.child_ids) for chunk in chunks],
                [chunk.source_file for chunk in chunks],
                [chunk.page_number for chunk in chunks],
                [chunk.embedding for chunk in chunks if chunk.embedding],
                [str(chunk.metadata) for chunk in chunks]
            ]
            
            # Insert data
            self.collection.insert(data)
            self.collection.flush()
            
            logger.info(f"Inserted {len(chunks)} chunks into vector database")
            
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
            
            # Prepare search parameters
            search_params = config.SEARCH_PARAMS
            
            # Build filter expression if content types specified
            filter_expr = None
            if content_types:
                content_type_values = [ct.value for ct in content_types]
                filter_expr = f"content_type in {content_type_values}"
            
            # Perform search
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=limit,
                expr=filter_expr,
                output_fields=["id", "content", "content_type", "chunk_type", 
                              "parent_id", "child_ids", "source_file", "page_number", "metadata"]
            )
            
            # Convert results to SearchResult objects
            search_results = []
            for hits in results:
                for hit in hits:
                    result = SearchResult(
                        chunk_id=hit.entity.get("id"),
                        content=hit.entity.get("content"),
                        content_type=ContentType(hit.entity.get("content_type")),
                        source_file=hit.entity.get("source_file"),
                        page_number=hit.entity.get("page_number"),
                        relevance_score=1 - hit.score,  # Convert distance to similarity
                        metadata=eval(hit.entity.get("metadata", "{}"))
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
            results = self.collection.query(
                expr=f"id == '{parent_id}'",
                output_fields=["id", "content", "content_type", "chunk_type", 
                              "parent_id", "child_ids", "source_file", "page_number", "metadata"]
            )
            
            if results:
                result = results[0]
                return DocumentChunk(
                    id=result["id"],
                    content=result["content"],
                    content_type=ContentType(result["content_type"]),
                    chunk_type=result["chunk_type"],
                    parent_id=result["parent_id"] or None,
                    child_ids=result["child_ids"].split(",") if result["child_ids"] else [],
                    source_file=result["source_file"],
                    page_number=result["page_number"],
                    metadata=eval(result["metadata"])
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
            
            stats = self.collection.get_statistics()
            return {
                "row_count": stats.get("row_count", 0),
                "collection_name": self.collection_name,
                "status": "loaded" if self.collection.has_index() else "unloaded"
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {}
    
    def delete_collection(self):
        """Delete collection"""
        try:
            if utility.has_collection(self.collection_name):
                utility.drop_collection(self.collection_name)
                logger.info(f"Collection {self.collection_name} deleted")
            else:
                logger.info(f"Collection {self.collection_name} does not exist")
                
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
            raise
    
    def close(self):
        """Close database connection"""
        try:
            if self.connection:
                connections.disconnect(self.collection_name)
                self.connection = None
                logger.info("Database connection closed")
        except Exception as e:
            logger.error(f"Error closing database connection: {e}")
