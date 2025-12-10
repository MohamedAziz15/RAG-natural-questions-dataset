"""Response quality filtering and validation."""
import logging
import re
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class ResponseQualityFilter:
    """Filter and validate response quality."""
    
    @staticmethod
    def calculate_confidence_score(response: str, context_docs: List[Dict],
                                  query: str) -> float:
        """Calculate confidence score for response.
        
        Args:
            response: Generated response
            query: Original query
            context_docs: Retrieved context documents
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        if not response or not context_docs:
            return 0.0
        
        scores = []
        
        # 1. Response length score (not too short, not too long)
        response_length = len(response.split())
        if 10 <= response_length <= 500:
            length_score = 1.0
        elif response_length < 10:
            length_score = response_length / 10.0
        else:
            length_score = max(0.5, 1.0 - (response_length - 500) / 1000.0)
        scores.append(length_score * 0.2)
        
        # 2. Keyword overlap with context
        query_terms = set(query.lower().split())
        response_terms = set(response.lower().split())
        context_terms = set()
        for doc in context_docs:
            content = doc.get('content', '').lower()
            context_terms.update(content.split())
        
        # Overlap with query
        query_overlap = len(query_terms & response_terms) / max(len(query_terms), 1)
        scores.append(query_overlap * 0.3)
        
        # Overlap with context
        context_overlap = len(context_terms & response_terms) / max(len(context_terms), 1)
        scores.append(min(context_overlap * 2.0, 1.0) * 0.3)  # Cap at 1.0
        
        # 3. Presence of uncertainty indicators (lower confidence)
        uncertainty_phrases = ['i don\'t know', 'i\'m not sure', 'unclear', 'uncertain',
                              'cannot determine', 'not enough information', 'no information']
        has_uncertainty = any(phrase in response.lower() for phrase in uncertainty_phrases)
        uncertainty_score = 0.3 if has_uncertainty else 1.0
        scores.append(uncertainty_score * 0.2)
        
        return sum(scores)
    
    @staticmethod
    def validate_response(response: str, min_length: int = 10,
                         max_length: int = 2000) -> Tuple[bool, Optional[str]]:
        """Validate response quality.
        
        Args:
            response: Response text
            min_length: Minimum response length
            max_length: Maximum response length
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not response:
            return False, "Response is empty"
        
        if len(response) < min_length:
            return False, f"Response too short (minimum {min_length} characters)"
        
        if len(response) > max_length:
            return False, f"Response too long (maximum {max_length} characters)"
        
        # Check for excessive repetition
        words = response.split()
        if len(words) > 0:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.3:
                return False, "Response contains excessive repetition"
        
        return True, None
    
    @staticmethod
    def filter_low_quality(response: str, context_docs: List[Dict],
                          query: str, threshold: float = 0.5) -> Tuple[bool, float]:
        """Filter low-quality responses.
        
        Args:
            response: Generated response
            context_docs: Retrieved context documents
            query: Original query
            threshold: Minimum confidence threshold
            
        Returns:
            Tuple of (is_acceptable, confidence_score)
        """
        confidence = ResponseQualityFilter.calculate_confidence_score(
            response, context_docs, query
        )
        is_valid, _ = ResponseQualityFilter.validate_response(response)
        
        is_acceptable = is_valid and confidence >= threshold
        
        return is_acceptable, confidence


class FallbackHandler:
    """Fallback mechanisms for low-confidence answers."""
    
    @staticmethod
    def generate_fallback_response(query: str, context_docs: List[Dict],
                                   confidence: float) -> str:
        """Generate fallback response when confidence is low.
        
        Args:
            query: Original query
            context_docs: Retrieved context documents
            confidence: Confidence score
            
        Returns:
            Fallback response
        """
        if not context_docs:
            return "I apologize, but I couldn't find relevant information to answer your question. Could you please rephrase it or provide more context?"
        
        # Try to extract a simple answer from the top context document
        top_doc = context_docs[0]
        content = top_doc.get('content', '')
        
        # Extract first sentence or first 200 characters
        sentences = re.split(r'[.!?]+', content)
        if sentences:
            fallback = sentences[0].strip()
            if len(fallback) > 200:
                fallback = fallback[:200] + "..."
            
            return f"Based on the available information, here's what I found: {fallback}\n\nNote: The confidence in this answer is relatively low ({confidence:.2f}). You may want to verify this information."
        
        return "I found some relevant information, but I'm not highly confident in the answer. Please verify the information or rephrase your question."



