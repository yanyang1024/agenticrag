import os
import base64
from typing import List, Dict, Any, Optional, Union
from loguru import logger
import numpy as np
from PIL import Image
from FlagEmbedding import BGEM3FlagModel

from models.document_models import DocumentChunk, ContentType
from config.config import config

class LocalMultimodalEmbedder:
    """Local multimodal embedder using BGE-M3 model"""
    
    def __init__(self):
        self.model = None
        self.model_name = config.EMBEDDING_MODEL_NAME
        self.use_fp16 = config.USE_FP16
        self.batch_size = config.BGE_BATCH_SIZE
        self.max_length = config.BGE_MAX_LENGTH
        
        # Initialize model
        self._load_model()
    
    def _load_model(self):
        """Load BGE-M3 model"""
        try:
            logger.info(f"Loading BGE-M3 model: {self.model_name}")
            
            # Create model cache directory if it doesn't exist
            os.makedirs(config.MODEL_CACHE_DIR, exist_ok=True)
            
            # Load model with caching
            self.model = BGEM3FlagModel(
                self.model_name,
                use_fp16=self.use_fp16,
                cache_folder=config.MODEL_CACHE_DIR
            )
            
            logger.info("BGE-M3 model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading BGE-M3 model: {e}")
            raise
    
    def resize_image(self, image_path: str, max_size: tuple = (1024, 1024)) -> str:
        """Resize image to optimal size for processing"""
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize while maintaining aspect ratio
                img.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                # Save resized image
                resized_path = image_path.replace('.', '_resized.')
                img.save(resized_path, 'JPEG', quality=config.IMAGE_QUALITY)
                
                return resized_path
        except Exception as e:
            logger.error(f"Error resizing image {image_path}: {e}")
            return image_path
    
    def get_text_embedding(self, text: str) -> List[float]:
        """Get text embedding using BGE-M3"""
        try:
            # Use BGE-M3 for dense embedding
            embeddings = self.model.encode(
                [text],
                batch_size=1,
                max_length=self.max_length
            )['dense_vecs']
            
            return embeddings[0].tolist()
            
        except Exception as e:
            logger.error(f"Error getting text embedding: {e}")
            raise
    
    def get_image_embedding(self, image_path: str) -> List[float]:
        """Get image embedding by describing the image"""
        try:
            # For images, we'll use a simple approach:
            # 1. Resize image for processing
            resized_path = self.resize_image(image_path)
            
            # 2. Create a description based on filename and basic info
            filename = os.path.basename(image_path)
            description = f"Image: {filename}"
            
            # 3. Get embedding of the description
            return self.get_text_embedding(description)
            
        except Exception as e:
            logger.error(f"Error getting image embedding: {e}")
            # Fallback to text embedding of image path
            return self.get_text_embedding(f"Image: {os.path.basename(image_path)}")
    
    def get_multimodal_embedding(self, chunk: DocumentChunk) -> List[float]:
        """Get multimodal embedding based on content type"""
        try:
            if chunk.content_type == ContentType.IMAGE:
                # For images, use image embedding
                if chunk.metadata.get('image_path'):
                    return self.get_image_embedding(chunk.metadata['image_path'])
                else:
                    # Fallback to text embedding of image description
                    return self.get_text_embedding(f"Image: {chunk.content}")
            
            elif chunk.content_type == ContentType.TABLE:
                # For tables, enhance text with table structure info
                enhanced_text = f"Table data: {chunk.content}"
                if chunk.metadata.get('headers'):
                    enhanced_text += f" Headers: {', '.join(chunk.metadata['headers'])}"
                return self.get_text_embedding(enhanced_text)
            
            else:
                # For text content, use regular text embedding
                return self.get_text_embedding(chunk.content)
                
        except Exception as e:
            logger.error(f"Error getting multimodal embedding for chunk {chunk.id}: {e}")
            # Fallback to basic text embedding
            return self.get_text_embedding(chunk.content)
    
    def batch_embed_chunks(self, chunks: List[DocumentChunk], batch_size: int = None) -> List[DocumentChunk]:
        """Batch process embeddings for multiple chunks"""
        if batch_size is None:
            batch_size = self.batch_size
            
        logger.info(f"Processing embeddings for {len(chunks)} chunks")
        
        embedded_chunks = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1}")
            
            for chunk in batch:
                try:
                    embedding = self.get_multimodal_embedding(chunk)
                    chunk.embedding = embedding
                    embedded_chunks.append(chunk)
                except Exception as e:
                    logger.error(f"Error embedding chunk {chunk.id}: {e}")
                    # Add chunk without embedding
                    embedded_chunks.append(chunk)
        
        logger.info(f"Successfully embedded {len([c for c in embedded_chunks if c.embedding])} chunks")
        return embedded_chunks
    
    def get_query_embedding(self, query: str) -> List[float]:
        """Get embedding for search query"""
        return self.get_text_embedding(query)
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings"""
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Compute cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error computing similarity: {e}")
            return 0.0
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "model_name": self.model_name,
            "use_fp16": self.use_fp16,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "cache_dir": config.MODEL_CACHE_DIR
        }
