import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from sqlalchemy.orm import Session

from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore
from src.database import Document, SessionLocal
from src.config import settings

logger = logging.getLogger(__name__)


class Retriever:
    """Document retriever for RAG system."""
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None,
                 vector_store: Optional[FAISSVectorStore] = None):
        """Initialize retriever.
        
        Args:
            embedding_model: Embedding model instance
            vector_store: Vector store instance
        """
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or FAISSVectorStore(
            dimension=self.embedding_model.get_dimension()
        )
    
    def retrieve(self, query: str, k: int = None, 
                 score_threshold: float = None,
                 filters: Optional[Dict] = None) -> List[Dict]:
        """Retrieve relevant documents for a query.
        
        Args:
            query: Query text
            k: Number of results to return
            score_threshold: Minimum similarity score
            filters: Optional metadata filters (e.g., {'domain': 'science'})
            
        Returns:
            List of retrieved documents with scores
        """
        k = k or settings.top_k
        score_threshold = score_threshold or settings.retrieval_score_threshold
        
        # Encode query
        query_embedding = self.embedding_model.encode(query)
        
        # Search vector store
        results = self.vector_store.search(
            query_embedding,
            k=k * 2 if filters else k,  # Get more results if filtering
            score_threshold=score_threshold
        )
        
        # Filter by metadata if specified
        if filters:
            filtered_results = []
            for vector_id, score, metadata in results:
                match = True
                for key, value in filters.items():
                    if metadata.get(key) != value:
                        match = False
                        break
                if match:
                    filtered_results.append((vector_id, score, metadata))
                    if len(filtered_results) >= k:
                        break
            results = filtered_results[:k]
        else:
            results = results[:k]
        
        # Fetch full documents from database
        db = SessionLocal()
        retrieved_docs = []
        
        try:
            for vector_id, score, metadata in results:
                doc_id = metadata.get('document_id')
                if doc_id:
                    doc = db.query(Document).filter(Document.id == doc_id).first()
                    if doc:
                        retrieved_docs.append({
                            'document_id': doc.id,
                            'content': doc.content,
                            'score': score,
                            'metadata': {
                                'question': doc.question,
                                'answer': doc.answer,
                                'question_type': doc.question_type,
                                'domain': doc.domain,
                                'difficulty': doc.difficulty,
                                **(doc.metadata or {}),
                                **metadata
                            }
                        })
        finally:
            db.close()
        
        return retrieved_docs
    
    def retrieve_batch(self, queries: List[str], k: int = None,
                      score_threshold: float = None) -> List[List[Dict]]:
        """Retrieve documents for multiple queries.
        
        Args:
            queries: List of query texts
            k: Number of results per query
            score_threshold: Minimum similarity score
            
        Returns:
            List of result lists, one per query
        """
        k = k or settings.top_k
        score_threshold = score_threshold or settings.retrieval_score_threshold
        
        # Encode all queries
        query_embeddings = self.embedding_model.encode_batch(queries)
        
        # Search vector store
        all_results = self.vector_store.search_batch(
            query_embeddings,
            k=k,
            score_threshold=score_threshold
        )
        
        # Fetch documents from database
        db = SessionLocal()
        all_retrieved_docs = []
        
        try:
            for results in all_results:
                retrieved_docs = []
                for vector_id, score, metadata in results:
                    doc_id = metadata.get('document_id')
                    if doc_id:
                        doc = db.query(Document).filter(Document.id == doc_id).first()
                        if doc:
                            retrieved_docs.append({
                                'document_id': doc.id,
                                'content': doc.content,
                                'score': score,
                                'metadata': {
                                    'question': doc.question,
                                    'answer': doc.answer,
                                    'question_type': doc.question_type,
                                    'domain': doc.domain,
                                    'difficulty': doc.difficulty,
                                    **(doc.metadata or {}),
                                    **metadata
                                }
                            })
                all_retrieved_docs.append(retrieved_docs)
        finally:
            db.close()
        
        return all_retrieved_docs



