import logging
from typing import List, Dict, Optional
import numpy as np
from sqlalchemy.orm import Session

from src.database import Document, get_db, SessionLocal
from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore
from src.config import settings

logger = logging.getLogger(__name__)


class DocumentIndexer:
    """Document indexing pipeline."""
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None,
                 vector_store: Optional[FAISSVectorStore] = None):
        """Initialize document indexer.
        
        Args:
            embedding_model: Embedding model instance
            vector_store: Vector store instance
        """
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or FAISSVectorStore(
            dimension=self.embedding_model.get_dimension()
        )
        self.db: Optional[Session] = None
    
    def index_documents(self, documents: List[Dict], batch_size: Optional[int] = None) -> int:
        """Index a list of documents.
        
        Args:
            documents: List of document dicts with 'content' and 'metadata'
            batch_size: Batch size for processing
            
        Returns:
            Number of documents indexed
        """
        batch_size = batch_size or settings.batch_size
        db = SessionLocal()
        
        try:
            indexed_count = 0
            
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                
                # Extract texts and metadata
                texts = [doc['content'] for doc in batch]
                metadata_list = [doc.get('metadata', {}) for doc in batch]
                
                # Generate embeddings
                logger.info(f"Generating embeddings for batch {i//batch_size + 1}...")
                embeddings = self.embedding_model.encode_batch(texts, batch_size=settings.embedding_batch_size)
                
                # Store in database and get IDs
                doc_ids = []
                for doc, meta in zip(batch, metadata_list):
                    db_doc = Document(
                        content=doc['content'],
                        metadata=meta,
                        question=meta.get('question'),
                        answer=meta.get('answer'),
                        question_type=meta.get('question_type'),
                        domain=meta.get('domain'),
                        difficulty=meta.get('difficulty')
                    )
                    db.add(db_doc)
                    db.flush()  # Get ID without committing
                    doc_ids.append(db_doc.id)
                
                db.commit()
                
                # Update metadata with document IDs
                for meta, doc_id in zip(metadata_list, doc_ids):
                    meta['document_id'] = doc_id
                
                # Add to vector store
                self.vector_store.add_vectors(embeddings, metadata_list)
                
                indexed_count += len(batch)
                logger.info(f"Indexed {indexed_count}/{len(documents)} documents")
            
            return indexed_count
            
        except Exception as e:
            db.rollback()
            logger.error(f"Indexing failed: {e}")
            raise
        finally:
            db.close()
    
    def index_single_document(self, content: str, metadata: Optional[Dict] = None) -> int:
        """Index a single document.
        
        Args:
            content: Document content
            metadata: Document metadata
            
        Returns:
            Document ID
        """
        return self.index_documents([{'content': content, 'metadata': metadata or {}}])
    
    def get_index_stats(self) -> Dict:
        """Get indexing statistics.
        
        Returns:
            Dictionary with statistics
        """
        db = SessionLocal()
        try:
            total_docs = db.query(Document).count()
            vector_count = self.vector_store.get_vector_count()
            
            return {
                'total_documents': total_docs,
                'total_vectors': vector_count,
                'embedding_dimension': self.embedding_model.get_dimension()
            }
        finally:
            db.close()
    
    def save_index(self, filepath: str):
        """Save vector store to disk.
        
        Args:
            filepath: Path to save index
        """
        self.vector_store.save(filepath)
        logger.info(f"Index saved to {filepath}")
    
    def load_index(self, filepath: str):
        """Load vector store from disk.
        
        Args:
            filepath: Path to load index from
        """
        self.vector_store.load(filepath)
        logger.info(f"Index loaded from {filepath}")



