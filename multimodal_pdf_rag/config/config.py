import os
from dotenv import load_dotenv
from typing import Dict, Any

load_dotenv()

class Config:
    """Configuration class for Multimodal PDF RAG system"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # LLM Configuration
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    
    # Milvus Configuration
    MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
    COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "multimodal_pdf_rag")
    
    # Document Processing Configuration
    DATA_DIR = os.getenv("DATA_DIR", "data")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
    
    # Chunking Configuration
    CHUNK_CONFIGS = {
        "technical": {"size": 500, "overlap": 0.15},
        "news": {"size": 300, "overlap": 0.20},
        "legal": {"size": 600, "overlap": 0.25},
        "general": {"size": 400, "overlap": 0.15}
    }
    
    # Parent-Child Chunking
    PARENT_CHUNK_SIZE = 1500
    CHILD_CHUNK_SIZE = 300
    
    # Image Processing
    MAX_IMAGE_SIZE = (1024, 1024)
    IMAGE_QUALITY = 85
    
    # Table Processing
    MAX_TABLE_ROWS = 20
    MAX_TABLE_COLS = 5
    
    # Search Configuration
    SEARCH_LIMIT = 5
    SEARCH_PARAMS = {"metric_type": "L2", "params": {"nprobe": 10}}
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Global config instance
config = Config()
