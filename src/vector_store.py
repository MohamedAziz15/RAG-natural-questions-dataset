import logging
import os
import pickle
from typing import List, Tuple, Optional, Dict
import numpy as np
import faiss

from src.config import settings

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS-based vector store for similarity search."""
    
    def __init__(self, dimension: Optional[int] = None, index_type: Optional[str] = None):
        """Initialize FAISS vector store.
        
        Args:
            dimension: Embedding dimension
            index_type: Index type ('L2' or 'cosine')
        """
        self.dimension = dimension or settings.faiss_dimension
        self.index_type = index_type or settings.faiss_index_type
        self.index: Optional[faiss.Index] = None
        self.id_to_metadata: Dict[int, Dict] = {}
        self.metadata_to_ids: Dict[str, List[int]] = {}
        self.next_id = 0
        
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize FAISS index."""
        if self.index_type == "cosine":
            # For cosine similarity, use inner product with normalized vectors
            self.index = faiss.IndexFlatIP(self.dimension)
        else:  # L2
            self.index = faiss.IndexFlatL2(self.dimension)
        
        logger.info(f"Initialized FAISS index: {self.index_type}, dimension: {self.dimension}")
    
    def add_vectors(self, vectors: np.ndarray, metadata: Optional[List[Dict]] = None):
        """Add vectors to the index.
        
        Args:
            vectors: Numpy array of embeddings (n_vectors, dimension)
            metadata: Optional list of metadata dictionaries
        """
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}")
        
        # Normalize for cosine similarity
        if self.index_type == "cosine":
            faiss.normalize_L2(vectors)
        
        n_vectors = vectors.shape[0]
        start_id = self.next_id
        
        # Add to index
        self.index.add(vectors.astype('float32'))
        
        # Store metadata
        if metadata:
            for i, meta in enumerate(metadata):
                vector_id = start_id + i
                self.id_to_metadata[vector_id] = meta
                
                # Index by document_id if present
                if 'document_id' in meta:
                    doc_id = str(meta['document_id'])
                    if doc_id not in self.metadata_to_ids:
                        self.metadata_to_ids[doc_id] = []
                    self.metadata_to_ids[doc_id].append(vector_id)
        
        self.next_id += n_vectors
        logger.info(f"Added {n_vectors} vectors to index. Total: {self.next_id}")
    
    def search(self, query_vector: np.ndarray, k: int = 5, 
               score_threshold: Optional[float] = None) -> List[Tuple[int, float, Dict]]:
        """Search for similar vectors.
        
        Args:
            query_vector: Query embedding (1, dimension) or (dimension,)
            k: Number of results to return
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of tuples (vector_id, score, metadata)
        """
        if self.index.ntotal == 0:
            return []
        
        # Reshape if needed
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        
        # Normalize for cosine similarity
        if self.index_type == "cosine":
            faiss.normalize_L2(query_vector)
        
        # Search
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vector.astype('float32'), k)
        
        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
            
            # Convert distance to similarity score
            if self.index_type == "cosine":
                score = float(dist)  # Already similarity (0-1)
            else:  # L2
                score = 1.0 / (1.0 + float(dist))  # Convert distance to similarity
            
            # Apply threshold
            if score_threshold and score < score_threshold:
                continue
            
            metadata = self.id_to_metadata.get(idx, {})
            results.append((int(idx), score, metadata))
        
        return results
    
    def search_batch(self, query_vectors: np.ndarray, k: int = 5,
                     score_threshold: Optional[float] = None) -> List[List[Tuple[int, float, Dict]]]:
        """Search for multiple queries.
        
        Args:
            query_vectors: Query embeddings (n_queries, dimension)
            k: Number of results per query
            score_threshold: Minimum similarity score threshold
            
        Returns:
            List of result lists, one per query
        """
        if self.index.ntotal == 0:
            return [[] for _ in range(query_vectors.shape[0])]
        
        # Normalize for cosine similarity
        if self.index_type == "cosine":
            faiss.normalize_L2(query_vectors)
        
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vectors.astype('float32'), k)
        
        all_results = []
        for dists, inds in zip(distances, indices):
            results = []
            for dist, idx in zip(dists, inds):
                if idx == -1:
                    continue
                
                if self.index_type == "cosine":
                    score = float(dist)
                else:
                    score = 1.0 / (1.0 + float(dist))
                
                if score_threshold and score < score_threshold:
                    continue
                
                metadata = self.id_to_metadata.get(idx, {})
                results.append((int(idx), score, metadata))
            
            all_results.append(results)
        
        return all_results
    
    def get_vector_count(self) -> int:
        """Get total number of vectors in index."""
        return self.index.ntotal
    
    def save(self, filepath: str):
        """Save index and metadata to disk.
        
        Args:
            filepath: Path to save index (without extension)
        """
        # Save FAISS index
        index_path = f"{filepath}.index"
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = f"{filepath}.metadata"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'id_to_metadata': self.id_to_metadata,
                'metadata_to_ids': self.metadata_to_ids,
                'next_id': self.next_id,
                'dimension': self.dimension,
                'index_type': self.index_type
            }, f)
        
        logger.info(f"Saved vector store to {filepath}")
    
    def load(self, filepath: str):
        """Load index and metadata from disk.
        
        Args:
            filepath: Path to load index from (without extension)
        """
        # Load FAISS index
        index_path = f"{filepath}.index"
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Index file not found: {index_path}")
        
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = f"{filepath}.metadata"
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.id_to_metadata = data['id_to_metadata']
            self.metadata_to_ids = data['metadata_to_ids']
            self.next_id = data['next_id']
            self.dimension = data['dimension']
            self.index_type = data['index_type']
        
        logger.info(f"Loaded vector store from {filepath}. Total vectors: {self.index.ntotal}")



