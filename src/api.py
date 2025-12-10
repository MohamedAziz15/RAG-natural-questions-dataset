"""FastAPI application with all endpoints."""
import logging
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
import uvicorn

from src.database import get_db, init_db
from src.rag_system import RAGSystem, ConversationContext
from src.indexing import DocumentIndexer
from src.dataset_processor import DatasetProcessor
from src.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Multilingual RAG System API",
    description="Retrieval-Augmented Generation system with multilingual support",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG system instance
rag_system: Optional[RAGSystem] = None
document_indexer: Optional[DocumentIndexer] = None


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global rag_system, document_indexer
    
    logger.info("Initializing RAG system...")
    try:
        # Initialize database
        init_db()
        
        # Initialize RAG system
        rag_system = RAGSystem()
        
        # Initialize document indexer
        from src.embeddings import EmbeddingModel
        from src.vector_store import FAISSVectorStore
        embedding_model = EmbeddingModel()
        vector_store = FAISSVectorStore(dimension=embedding_model.get_dimension())
        document_indexer = DocumentIndexer(embedding_model, vector_store)
        
        # Try to load existing index
        try:
            vector_store.load("./data/faiss_index")
            logger.info("Loaded existing FAISS index")
        except FileNotFoundError:
            logger.info("No existing index found, will create new one")
        
        logger.info("RAG system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise


# Request/Response models
class QueryRequest(BaseModel):
    query: str = Field(..., description="User query")
    k: Optional[int] = Field(None, description="Number of documents to retrieve")
    generate_answer: Optional[bool] = Field(True, description="Whether to generate answer")
    filters: Optional[Dict[str, Any]] = Field(None, description="Metadata filters")
    use_cache: Optional[bool] = Field(True, description="Whether to use cache")


class ConversationMessage(BaseModel):
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ConversationRequest(BaseModel):
    query: str = Field(..., description="Current query")
    history: List[ConversationMessage] = Field(default_factory=list, description="Conversation history")
    k: Optional[int] = Field(None, description="Number of documents to retrieve")
    generate_answer: Optional[bool] = Field(True, description="Whether to generate answer")


class DocumentRequest(BaseModel):
    content: str = Field(..., description="Document content")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Document metadata")


class BatchQueryRequest(BaseModel):
    queries: List[str] = Field(..., description="List of queries")
    k: Optional[int] = Field(None, description="Number of documents per query")


class IndexRequest(BaseModel):
    filepath: Optional[str] = Field(None, description="Path to dataset file")
    question_col: str = Field("question", description="Question column name")
    answer_col: str = Field("answer", description="Answer column name")
    max_rows: Optional[int] = Field(None, description="Maximum rows to process")


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Multilingual RAG System API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "rag_system_initialized": rag_system is not None
    }


@app.post("/query", response_model=Dict)
async def query_endpoint(request: QueryRequest):
    """Query endpoint for single queries."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        result = rag_system.query(
            query_text=request.query,
            k=request.k,
            use_cache=request.use_cache,
            generate_answer=request.generate_answer,
            filters=request.filters
        )
        return result
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/conversation", response_model=Dict)
async def conversation_query(request: ConversationRequest):
    """Query endpoint with conversation context."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        # Build conversation context
        context = ConversationContext(
            messages=[{"role": msg.role, "content": msg.content} for msg in request.history]
        )
        
        result = rag_system.query(
            query_text=request.query,
            k=request.k,
            conversation_context=context,
            generate_answer=request.generate_answer
        )
        return result
    except Exception as e:
        logger.error(f"Conversation query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/batch", response_model=List[Dict])
async def batch_query(request: BatchQueryRequest):
    """Batch query endpoint."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        results = rag_system.batch_query(request.queries, k=request.k)
        return results
    except Exception as e:
        logger.error(f"Batch query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents")
async def add_document(request: DocumentRequest, background_tasks: BackgroundTasks):
    """Add a single document to the index."""
    if not document_indexer:
        raise HTTPException(status_code=503, detail="Document indexer not initialized")
    
    try:
        doc_id = document_indexer.index_single_document(
            content=request.content,
            metadata=request.metadata
        )
        return {"document_id": doc_id, "status": "indexed"}
    except Exception as e:
        logger.error(f"Document indexing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/index/dataset")
async def index_dataset(request: IndexRequest, background_tasks: BackgroundTasks):
    """Index dataset from file."""
    if not document_indexer:
        raise HTTPException(status_code=503, detail="Document indexer not initialized")
    
    try:
        processor = DatasetProcessor()
        
        # Process dataset
        filepath = request.filepath or f"{settings.dataset_path}/Natural-Questions-Base.csv"
        chunks = processor.process_dataset(
            processor.load_dataset(filepath),
            question_col=request.question_col,
            answer_col=request.answer_col,
            max_rows=request.max_rows
        )
        
        # Index documents in background
        def index_in_background():
            document_indexer.index_documents(chunks)
            document_indexer.save_index("./data/faiss_index")
        
        background_tasks.add_task(index_in_background)
        
        return {
            "status": "processing",
            "chunks_processed": len(chunks),
            "message": "Dataset indexing started in background"
        }
    except Exception as e:
        logger.error(f"Dataset indexing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/index/stats")
async def get_index_stats():
    """Get indexing statistics."""
    if not document_indexer:
        raise HTTPException(status_code=503, detail="Document indexer not initialized")
    
    try:
        stats = document_indexer.get_index_stats()
        return stats
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/queries/history")
async def get_query_history(limit: int = 10, db: Session = Depends(get_db)):
    """Get query history."""
    from src.database import Query
    
    try:
        queries = db.query(Query).order_by(Query.created_at.desc()).limit(limit).all()
        return [
            {
                "id": q.id,
                "query": q.query_text,
                "response": q.response,
                "confidence": q.confidence_score,
                "timestamp": q.created_at.isoformat()
            }
            for q in queries
        ]
    except Exception as e:
        logger.error(f"Failed to get query history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cache/clear")
async def clear_cache():
    """Clear cache."""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        rag_system.cache_manager.clear()
        return {"status": "cache_cleared"}
    except Exception as e:
        logger.error(f"Cache clear failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )

