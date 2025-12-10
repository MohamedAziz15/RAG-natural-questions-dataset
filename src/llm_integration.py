"""LLM integration for answer generation."""
import logging
from typing import List, Dict, Optional
import os

from src.config import settings

logger = logging.getLogger(__name__)

# Try to import LLM clients
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False
    logger.warning("Groq SDK not available")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI SDK not available")


class LLMClient:
    """LLM client wrapper for multiple providers."""
    
    def __init__(self, provider: Optional[str] = None, api_key: Optional[str] = None):
        """Initialize LLM client.
        
        Args:
            provider: LLM provider ('groq' or 'openai')
            api_key: API key (if None, uses environment variable)
        """
        self.provider = provider or settings.llm_provider
        self.api_key = api_key or settings.llm_api_key or os.getenv('LLM_API_KEY')
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        
        if self.provider == "groq":
            if not GROQ_AVAILABLE:
                raise ImportError("Groq SDK not installed. Install with: pip install groq")
            if not self.api_key:
                self.api_key = os.getenv('GROQ_API_KEY')
            if not self.api_key:
                raise ValueError("Groq API key not provided")
            self.client = Groq(api_key=self.api_key)
        
        elif self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI SDK not installed. Install with: pip install openai")
            if not self.api_key:
                self.api_key = os.getenv('OPENAI_API_KEY')
            if not self.api_key:
                raise ValueError("OpenAI API key not provided")
            self.client = OpenAI(api_key=self.api_key)
        
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                temperature: Optional[float] = None,
                max_tokens: Optional[int] = None) -> str:
        """Generate response from LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Temperature for generation
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text
        """
        temperature = temperature or self.temperature
        max_tokens = max_tokens or self.max_tokens
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            if self.provider == "groq":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
            
            elif self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return response.choices[0].message.content
        
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise


class PromptEngineer:
    """Context-aware prompt engineering."""
    
    @staticmethod
    def build_rag_prompt(query: str, context_docs: List[Dict],
                        include_metadata: bool = True) -> str:
        """Build RAG prompt with context documents.
        
        Args:
            query: User query
            context_docs: Retrieved context documents
            include_metadata: Whether to include document metadata
            
        Returns:
            Formatted prompt
        """
        system_prompt = """You are a helpful AI assistant that answers questions based on the provided context documents. 
Use only the information from the context to answer the question. If the context doesn't contain enough information, 
say so clearly. Be concise and accurate."""

        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            content = doc.get('content', '')
            metadata_info = ""
            
            if include_metadata:
                meta = doc.get('metadata', {})
                if meta.get('question'):
                    metadata_info = f"\n[Source Question: {meta['question']}]"
                if meta.get('domain'):
                    metadata_info += f"\n[Domain: {meta['domain']}]"
            
            context_parts.append(f"Context {i}:{metadata_info}\n{content}\n")
        
        context_text = "\n".join(context_parts)
        
        prompt = f"""{system_prompt}

Context Documents:
{context_text}

Question: {query}

Answer:"""
        
        return prompt
    
    @staticmethod
    def build_conversational_prompt(query: str, context_docs: List[Dict],
                                   conversation_history: Optional[List[Dict]] = None) -> str:
        """Build conversational prompt with history.
        
        Args:
            query: Current query
            context_docs: Retrieved context documents
            conversation_history: Previous conversation messages
            
        Returns:
            Formatted prompt
        """
        system_prompt = """You are a helpful AI assistant engaged in a conversation. 
Use the provided context documents to answer questions. Consider the conversation history 
to provide coherent and contextually appropriate responses."""
        
        # Add conversation history
        history_text = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history[-5:]:  # Last 5 messages
                role = "User" if msg.get('role') == 'user' else "Assistant"
                content = msg.get('content', '')
                history_parts.append(f"{role}: {content}")
            history_text = "\n".join(history_parts) + "\n\n"
        
        # Build context
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            content = doc.get('content', '')
            context_parts.append(f"Context {i}:\n{content}\n")
        context_text = "\n".join(context_parts)
        
        prompt = f"""{system_prompt}

Conversation History:
{history_text}

Context Documents:
{context_text}

Current Question: {query}

Answer:"""
        
        return prompt



