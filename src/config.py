from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings."""
    
    # Database
    database_url: str = "sqlite:///./rag_database.db"
    database_echo: bool = False
    
    # Embeddings
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    
    # FAISS
    faiss_index_type: str = "L2"  # L2 or cosine
    faiss_dimension: int = 384  # Default for multilingual-MiniLM
    
    # Retrieval
    top_k: int = 5
    retrieval_score_threshold: float = 0.5
    
    # LLM
    llm_provider: str = "groq"  # groq or openai
    llm_api_key: Optional[str] = None
    llm_model: str = "llama-3.1-70b-versatile"  # For Groq
    llm_temperature: float = 0.7
    llm_max_tokens: int = 1000
    
    # Processing
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_chunk_length: int = 1000
    
    # Caching
    cache_enabled: bool = True
    cache_ttl: int = 3600  # seconds
    
    # Performance
    batch_size: int = 100
    max_workers: int = 4
    
    # Dataset
    dataset_path: str = "./data"
    kaggle_dataset: str = "frankossai/natural-questions-dataset"
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 8001
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()

