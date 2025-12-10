"""Query processing, normalization, and multi-turn conversation support."""
import logging
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from src.preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)


@dataclass
class ConversationContext:
    """Represents a conversation context."""
    messages: List[Dict[str, str]]  # List of {'role': 'user'/'assistant', 'content': '...'}
    max_history: int = 5


class QueryProcessor:
    """Query processing and enhancement."""
    
    def __init__(self):
        """Initialize query processor."""
        self.preprocessor = TextPreprocessor()
    
    def normalize_query(self, query: str) -> str:
        """Normalize query text.
        
        Args:
            query: Raw query text
            
        Returns:
            Normalized query
        """
        # Basic preprocessing
        normalized = self.preprocessor.preprocess(query, correct_grammar=False)
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        
        # Ensure question mark for questions
        if normalized and not normalized.endswith(('?', '.', '!')):
            if any(word in normalized.lower() for word in ['what', 'who', 'when', 'where', 'why', 'how', 'is', 'are', 'can', 'do']):
                normalized += '?'
        
        return normalized
    
    def expand_query(self, query: str, method: str = "synonyms") -> List[str]:
        """Expand query with related terms.
        
        Args:
            query: Original query
            method: Expansion method ('synonyms', 'keywords', 'none')
            
        Returns:
            List of expanded query variations
        """
        if method == "none":
            return [query]
        
        expanded = [query]
        
        if method == "keywords":
            # Extract key terms (simple approach: nouns and important words)
            words = query.lower().split()
            # Remove stop words (simple list)
            stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                         'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                         'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'}
            keywords = [w for w in words if w not in stop_words and len(w) > 2]
            
            # Create variations with key terms
            if keywords:
                expanded.append(' '.join(keywords))
        
        elif method == "synonyms":
            # Simple synonym expansion (can be enhanced with WordNet or similar)
            # For now, just return original query
            pass
        
        return expanded
    
    def process_with_context(self, query: str, context: Optional[ConversationContext] = None) -> str:
        """Process query with conversation context.
        
        Args:
            query: Current query
            context: Conversation context
            
        Returns:
            Enhanced query with context
        """
        normalized_query = self.normalize_query(query)
        
        if not context or not context.messages:
            return normalized_query
        
        # Build context-aware query
        # Include recent conversation history
        recent_messages = context.messages[-context.max_history:]
        
        context_parts = []
        for msg in recent_messages:
            if msg['role'] == 'user':
                context_parts.append(f"Previous question: {msg['content']}")
            elif msg['role'] == 'assistant':
                context_parts.append(f"Previous answer: {msg['content'][:200]}...")  # Truncate long answers
        
        if context_parts:
            context_text = " ".join(context_parts)
            enhanced_query = f"{context_text} Current question: {normalized_query}"
            return enhanced_query
        
        return normalized_query
    
    def extract_key_terms(self, query: str) -> List[str]:
        """Extract key terms from query.
        
        Args:
            query: Query text
            
        Returns:
            List of key terms
        """
        # Simple keyword extraction
        words = re.findall(r'\b\w+\b', query.lower())
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                     'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
                     'what', 'who', 'when', 'where', 'why', 'how'}
        
        key_terms = [w for w in words if w not in stop_words and len(w) > 2]
        return list(set(key_terms))  # Remove duplicates


class RelevanceScorer:
    """Relevance scoring and ranking algorithms."""
    
    @staticmethod
    def calculate_bm25_score(query_terms: List[str], document: str, 
                            k1: float = 1.5, b: float = 0.75) -> float:
        """Calculate BM25 relevance score.
        
        Args:
            query_terms: List of query terms
            document: Document text
            k1: BM25 parameter k1
            b: BM25 parameter b
            
        Returns:
            BM25 score
        """
        if not query_terms or not document:
            return 0.0
        
        doc_terms = document.lower().split()
        doc_length = len(doc_terms)
        avg_doc_length = doc_length  # Simplified: use current doc length as average
        
        score = 0.0
        term_freqs = {}
        for term in doc_terms:
            term_freqs[term] = term_freqs.get(term, 0) + 1
        
        for term in query_terms:
            term_lower = term.lower()
            if term_lower in term_freqs:
                tf = term_freqs[term_lower]
                idf = 1.0  # Simplified IDF
                
                # BM25 formula
                numerator = idf * tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * (doc_length / avg_doc_length))
                score += numerator / denominator
        
        return score
    
    @staticmethod
    def rerank_results(query: str, results: List[Dict], 
                      use_bm25: bool = True) -> List[Dict]:
        """Rerank retrieval results using multiple signals.
        
        Args:
            query: Original query
            results: List of retrieved documents with scores
            use_bm25: Whether to use BM25 for reranking
            
        Returns:
            Reranked results
        """
        if not results:
            return results
        
        query_terms = query.lower().split()
        
        # Combine semantic similarity with keyword-based scoring
        for result in results:
            semantic_score = result.get('score', 0.0)
            
            if use_bm25:
                content = result.get('content', '')
                bm25_score = RelevanceScorer.calculate_bm25_score(query_terms, content)
                
                # Combine scores (weighted average)
                combined_score = 0.7 * semantic_score + 0.3 * bm25_score
                result['combined_score'] = combined_score
                result['bm25_score'] = bm25_score
            else:
                result['combined_score'] = semantic_score
        
        # Sort by combined score
        results.sort(key=lambda x: x.get('combined_score', 0.0), reverse=True)
        
        return results



