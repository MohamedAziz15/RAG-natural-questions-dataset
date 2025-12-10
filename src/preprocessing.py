import re
import logging
from typing import List, Dict, Optional
from bs4 import BeautifulSoup
import language_tool_python

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """Text preprocessing with cleaning and grammar correction."""
    
    def __init__(self, language: str = "en-US"):
        """Initialize preprocessor.
        
        Args:
            language: Language code for LanguageTool (e.g., 'en-US', 'es-ES')
        """
        self.language = language
        try:
            self.tool = language_tool_python.LanguageTool(language)
        except Exception as e:
            logger.warning(f"LanguageTool initialization failed: {e}. Grammar correction disabled.")
            self.tool = None
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        return re.sub(url_pattern, '', text)
    
    def remove_hashtags(self, text: str) -> str:
        """Remove hashtags from text."""
        return re.sub(r'#\w+', '', text)
    
    def remove_mentions(self, text: str) -> str:
        """Remove user mentions from text."""
        return re.sub(r'@\w+', '', text)
    
    def remove_special_chars(self, text: str) -> str:
        """Remove excessive special characters while preserving punctuation."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove excessive punctuation (keep single instances)
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'[.]{3,}', '...', text)
        return text.strip()
    
    def clean_html(self, text: str) -> str:
        """Remove HTML tags and extract text."""
        soup = BeautifulSoup(text, 'lxml')
        return soup.get_text(separator=' ', strip=True)
    
    def correct_grammar(self, text: str) -> str:
        """Correct grammatical errors using LanguageTool.
        
        Args:
            text: Input text
            
        Returns:
            Corrected text
        """
        if not self.tool:
            return text
        
        try:
            matches = self.tool.check(text)
            corrected_text = text
            # Apply corrections in reverse order to maintain positions
            for match in reversed(matches):
                if match.replacements:
                    start = match.offset
                    end = match.offset + match.errorLength
                    corrected_text = (
                        corrected_text[:start] + 
                        match.replacements[0] + 
                        corrected_text[end:]
                    )
            return corrected_text
        except Exception as e:
            logger.warning(f"Grammar correction failed: {e}")
            return text
    
    def preprocess(self, text: str, correct_grammar: bool = True) -> str:
        """Complete preprocessing pipeline.
        
        Args:
            text: Input text
            correct_grammar: Whether to apply grammar correction
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
        
        # Clean HTML first
        text = self.clean_html(text)
        
        # Remove web-specific elements
        text = self.remove_urls(text)
        text = self.remove_hashtags(text)
        text = self.remove_mentions(text)
        
        # Remove special characters
        text = self.remove_special_chars(text)
        
        # Grammar correction (optional, can be slow)
        if correct_grammar:
            text = self.correct_grammar(text)
        
        return text.strip()
    
    def preprocess_batch(self, texts: List[str], correct_grammar: bool = False) -> List[str]:
        """Preprocess a batch of texts.
        
        Args:
            texts: List of input texts
            correct_grammar: Whether to apply grammar correction (disabled by default for speed)
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text, correct_grammar=correct_grammar) for text in texts]


def detect_question_type(question: str) -> str:
    """Detect question type based on question words.
    
    Args:
        question: Question text
        
    Returns:
        Question type (e.g., 'what', 'who', 'when', 'where', 'why', 'how', 'yes_no', 'other')
    """
    question_lower = question.lower().strip()
    
    if question_lower.startswith('what'):
        return 'what'
    elif question_lower.startswith('who'):
        return 'who'
    elif question_lower.startswith('when'):
        return 'when'
    elif question_lower.startswith('where'):
        return 'where'
    elif question_lower.startswith('why'):
        return 'why'
    elif question_lower.startswith('how'):
        return 'how'
    elif question_lower.startswith(('is', 'are', 'was', 'were', 'do', 'does', 'did', 'can', 'could', 'will', 'would')):
        return 'yes_no'
    else:
        return 'other'


def estimate_difficulty(question: str, answer: str) -> str:
    """Estimate question difficulty based on length and complexity.
    
    Args:
        question: Question text
        answer: Answer text
        
    Returns:
        Difficulty level ('easy', 'medium', 'hard')
    """
    question_words = len(question.split())
    answer_words = len(answer.split()) if answer else 0
    
    # Simple heuristic based on length
    if question_words <= 5 and answer_words <= 20:
        return 'easy'
    elif question_words <= 10 and answer_words <= 50:
        return 'medium'
    else:
        return 'hard'


def detect_domain(text: str) -> str:
    """Detect domain/category based on keywords.
    
    Args:
        text: Text to analyze
        
    Returns:
        Detected domain
    """
    text_lower = text.lower()
    
    # Simple keyword-based domain detection
    domains = {
        'science': ['science', 'scientific', 'research', 'experiment', 'theory', 'hypothesis'],
        'history': ['history', 'historical', 'ancient', 'war', 'empire', 'civilization'],
        'geography': ['country', 'city', 'continent', 'ocean', 'mountain', 'river'],
        'technology': ['technology', 'computer', 'software', 'internet', 'digital', 'algorithm'],
        'sports': ['sport', 'game', 'player', 'team', 'championship', 'tournament'],
        'entertainment': ['movie', 'film', 'actor', 'music', 'song', 'artist'],
        'general': []
    }
    
    for domain, keywords in domains.items():
        if domain == 'general':
            continue
        if any(keyword in text_lower for keyword in keywords):
            return domain
    
    return 'general'

