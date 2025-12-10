"""Complete RAG system integrating all components."""
import logging
from typing import List, Dict, Optional
from datetime import datetime

from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore
from src.retrieval import Retriever
from src.query_processing import QueryProcessor, ConversationContext, RelevanceScorer
from src.llm_integration import LLMClient, PromptEngineer
from src.response_quality import ResponseQualityFilter, FallbackHandler
from src.caching import CacheManager
from src.database import Query, SessionLocal
from src.config import settings

logger = logging.getLogger(__name__)


class RAGSystem:
    """Complete RAG system with all features."""
    
    def __init__(self, embedding_model: Optional[EmbeddingModel] = None,
                 vector_store: Optional[FAISSVectorStore] = None,
                 llm_client: Optional[LLMClient] = None):
        """Initialize RAG system.
        
        Args:
            embedding_model: Embedding model instance
            vector_store: Vector store instance
            llm_client: LLM client instance
        """
        self.embedding_model = embedding_model or EmbeddingModel()
        self.vector_store = vector_store or FAISSVectorStore(
            dimension=self.embedding_model.get_dimension()
        )
        self.retriever = Retriever(self.embedding_model, self.vector_store)
        self.query_processor = QueryProcessor()
        self.llm_client = llm_client
        if not self.llm_client:
            try:
                self.llm_client = LLMClient()
            except Exception as e:
                logger.warning(f"LLM client initialization failed: {e}. Answer generation disabled.")
                self.llm_client = None
        
        self.cache_manager = CacheManager()
        self.quality_filter = ResponseQualityFilter()
        self.fallback_handler = FallbackHandler()
    
    def query(self, query_text: str, k: int = None,
             conversation_context: Optional[ConversationContext] = None,
             use_cache: bool = True,
             generate_answer: bool = True,
             filters: Optional[Dict] = None) -> Dict:
        """Process a query and generate answer.
        
        Args:
            query_text: User query
            k: Number of documents to retrieve
            conversation_context: Optional conversation context
            use_cache: Whether to use caching
            generate_answer: Whether to generate answer with LLM
            filters: Optional metadata filters
            
        Returns:
            Dictionary with query results
        """
        start_time = datetime.now()
        
        # Check cache
        if use_cache:
            cached_result = self.cache_manager.get(query_text, filters)
            if cached_result:
                logger.info("Returning cached result")
                return cached_result
        
        # Process query
        if conversation_context:
            processed_query = self.query_processor.process_with_context(
                query_text, conversation_context
            )
        else:
            processed_query = self.query_processor.normalize_query(query_text)
        
        # Retrieve documents
        retrieved_docs = self.retriever.retrieve(
            processed_query,
            k=k or settings.top_k,
            filters=filters
        )
        
        # Rerank results
        if retrieved_docs:
            retrieved_docs = RelevanceScorer.rerank_results(
                processed_query, retrieved_docs
            )
        
        # Generate answer
        answer = None
        confidence = 0.0
        
        if generate_answer and self.llm_client and retrieved_docs:
            # Build prompt
            if conversation_context:
                prompt = PromptEngineer.build_conversational_prompt(
                    query_text,
                    retrieved_docs,
                    conversation_context.messages
                )
            else:
                prompt = PromptEngineer.build_rag_prompt(
                    query_text,
                    retrieved_docs
                )
            
            # Generate response
            try:
                answer = self.llm_client.generate(prompt)
                
                # Calculate confidence
                is_acceptable, confidence = self.quality_filter.filter_low_quality(
                    answer, retrieved_docs, query_text
                )
                
                # Use fallback if low confidence
                if not is_acceptable:
                    logger.warning(f"Low confidence answer ({confidence:.2f}), using fallback")
                    answer = self.fallback_handler.generate_fallback_response(
                        query_text, retrieved_docs, confidence
                    )
            
            except Exception as e:
                logger.error(f"Answer generation failed: {e}")
                if retrieved_docs:
                    answer = self.fallback_handler.generate_fallback_response(
                        query_text, retrieved_docs, 0.0
                    )
        
        # Build result
        processing_time = (datetime.now() - start_time).total_seconds()
        
        result = {
            'query': query_text,
            'processed_query': processed_query,
            'answer': answer,
            'retrieved_documents': retrieved_docs,
            'confidence_score': confidence,
            'num_retrieved': len(retrieved_docs),
            'processing_time_seconds': processing_time,
            'timestamp': datetime.now().isoformat()
        }
        
        # Cache result
        if use_cache:
            self.cache_manager.set(query_text, result, filters)
        
        # Store query in database
        self._store_query(query_text, processed_query, answer, confidence, retrieved_docs, conversation_context)
        
        return result
    
    def _store_query(self, query_text: str, processed_query: str,
                    answer: Optional[str], confidence: float,
                    retrieved_docs: List[Dict],
                    conversation_context: Optional[ConversationContext]):
        """Store query in database."""
        db = SessionLocal()
        try:
            context_data = None
            if conversation_context:
                context_data = conversation_context.messages
            
            query_record = Query(
                query_text=query_text,
                processed_query=processed_query,
                context=context_data,
                response=answer,
                confidence_score=confidence,
                retrieved_docs=[{
                    'document_id': doc.get('document_id'),
                    'score': doc.get('score'),
                    'content_preview': doc.get('content', '')[:200]
                } for doc in retrieved_docs]
            )
            db.add(query_record)
            db.commit()
        except Exception as e:
            db.rollback()
            logger.warning(f"Failed to store query: {e}")
        finally:
            db.close()
    
    def batch_query(self, queries: List[str], k: int = None) -> List[Dict]:
        """Process multiple queries in batch.
        
        Args:
            queries: List of query texts
            k: Number of documents per query
            
        Returns:
            List of result dictionaries
        """
        results = []
        for query in queries:
            result = self.query(query, k=k, generate_answer=False)  # Skip LLM for batch
            results.append(result)
        return results



