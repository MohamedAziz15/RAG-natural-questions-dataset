import logging
from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from src.config import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Multilingual embedding model wrapper."""
    
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        """Initialize embedding model.
        
        Args:
            model_name: Name of the Sentence Transformer model
            device: Device to run model on ('cpu' or 'cuda')
        """
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        
        logger.info(f"Loading embedding model: {self.model_name} on {self.device}")
        try:
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Dimension: {self.dimension}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def encode(self, texts: Union[str, List[str]], batch_size: Optional[int] = None, 
               normalize: bool = True) -> np.ndarray:
        """Encode texts into embeddings.
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for encoding
            normalize: Whether to normalize embeddings
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        batch_size = batch_size or settings.embedding_batch_size
        
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=len(texts) > 100
            )
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Encoding failed: {e}")
            raise
    
    def encode_batch(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Encode a batch of texts.
        
        Args:
            texts: List of texts
            batch_size: Batch size for encoding
            
        Returns:
            Numpy array of embeddings
        """
        return self.encode(texts, batch_size=batch_size)
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        return self.dimension



