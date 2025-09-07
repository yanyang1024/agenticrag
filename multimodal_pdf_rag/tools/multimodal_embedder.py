import os
import base64
from typing import List, Dict, Any, Optional, Union
from loguru import logger
import numpy as np
from PIL import Image
import openai
from sentence_transformers import SentenceTransformer

from models.document_models import DocumentChunk, ContentType
from config.config import config

class MultimodalEmbedder:
    """Multimodal embedder for text and images"""
    
    def __init__(self):
        self.openai_client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
        self.text_model = config.EMBEDDING_MODEL
        self.embedding_dim = config.EMBEDDING_DIM
        
        # Initialize local text embedding model as fallback
        try:
            self.local_text_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("Local text embedding model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load local text model: {e}")
            self.local_text_model = None
    
    def encode_image_to_base64(self, image_path: str) -> str:
        """Encode image to base64 for OpenAI API"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding image {image_path}: {e}")
            return ""
    
    def resize_image(self, image_path: str, max_size: tuple = (1024, 1024)) -> str:
        """Resize image to optimal size for embedding"""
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
    
    def get_text_embedding_openai(self, text: str) -> List[float]:
        """Get text embedding using OpenAI API"""
        try:
            response = self.openai_client.embeddings.create(
                model=self.text_model,
                input=text
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error getting OpenAI text embedding: {e}")
            raise
    
    def get_text_embedding_local(self, text: str) -> List[float]:
        """Get text embedding using local model"""
        if self.local_text_model is None:
            raise ValueError("Local text model not available")
        
        try:
            embedding = self.local_text_model.encode(text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Error getting local text embedding: {e}")
            raise
    
    def get_text_embedding(self, text: str, use_local: bool = False) -> List[float]:
        """Get text embedding with fallback"""
        if use_local and self.local_text_model is not None:
            return self.get_text_embedding_local(text)
        else:
            return self.get_text_embedding_openai(text)
    
    def get_image_embedding(self, image_path: str) -> List[float]:
        """Get image embedding using OpenAI Vision API"""
        try:
            # Resize image for optimal processing
            resized_path = self.resize_image(image_path)
            
            # Encode image
            base64_image = self.encode_image_to_base64(resized_path)
            if not base64_image:
                raise ValueError("Failed to encode image")
            
            # Get embedding using OpenAI Vision
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Describe this image in detail for embedding purposes."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=500
            )
            
            # Get text description and embed it
            description = response.choices[0].message.content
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
    
    def batch_embed_chunks(self, chunks: List[DocumentChunk], batch_size: int = 100) -> List[DocumentChunk]:
        """Batch process embeddings for multiple chunks"""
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
