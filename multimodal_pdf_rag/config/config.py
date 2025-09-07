import os
from dotenv import load_dotenv
from typing import Dict, Any

load_dotenv()

class Config:
    """Configuration class for Local Multimodal PDF RAG system"""
    
    # Local Model Configuration
    LLM_MODEL_NAME = "Qwen/Qwen3-0.6B"
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
    
    # Model Settings
    USE_FP16 = True  # Use FP16 for faster computation
    DEVICE_MAP = "auto"  # Auto device mapping for GPU/CPU
    TORCH_DTYPE = "auto"
    
    # Local Vector Database Configuration (ChromaDB)
    VECTOR_DB_TYPE = "chromadb"  # Use ChromaDB instead of Milvus
    CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "multimodal_pdf_rag")
    
    # Document Processing Configuration
    DATA_DIR = os.getenv("DATA_DIR", "data")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
    MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./model_cache")
    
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
    SIMILARITY_THRESHOLD = 0.7
    
    # BGE-M3 Configuration
    BGE_BATCH_SIZE = 12
    BGE_MAX_LENGTH = 8192
    
    # Qwen3 Configuration
    QWEN_MAX_NEW_TOKENS = 2048
    QWEN_TEMPERATURE = 0.7
    QWEN_TOP_P = 0.9
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Performance Settings
    ENABLE_GPU = os.getenv("ENABLE_GPU", "true").lower() == "true"
    MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))

# Global config instance
config = Config()
