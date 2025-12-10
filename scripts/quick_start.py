"""Quick start script to set up and test the RAG system."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from src.database import init_db
from src.rag_system import RAGSystem
from src.indexing import DocumentIndexer
from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def setup_database():
    """Initialize database."""
    logger.info("Initializing database...")
    try:
        init_db()
        logger.info("✓ Database initialized")
        return True
    except Exception as e:
        logger.error(f"✗ Database initialization failed: {e}")
        return False


def test_rag_system():
    """Test RAG system with sample data."""
    logger.info("Testing RAG system...")
    
    try:
        # Initialize components
        embedding_model = EmbeddingModel()
        vector_store = FAISSVectorStore(dimension=embedding_model.get_dimension())
        indexer = DocumentIndexer(embedding_model, vector_store)
        rag = RAGSystem(embedding_model, vector_store)
        
        # Add sample documents
        sample_docs = [
            {
                'content': 'Python is a high-level programming language known for its simplicity and readability. It was created by Guido van Rossum.',
                'metadata': {'domain': 'technology', 'topic': 'programming', 'question': 'What is Python?'}
            },
            {
                'content': 'Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.',
                'metadata': {'domain': 'technology', 'topic': 'AI', 'question': 'What is machine learning?'}
            },
            {
                'content': 'The Eiffel Tower is an iron lattice tower located in Paris, France. It was completed in 1889 and is one of the most recognizable structures in the world.',
                'metadata': {'domain': 'geography', 'topic': 'landmarks', 'question': 'Where is the Eiffel Tower?'}
            }
        ]
        
        logger.info("Indexing sample documents...")
        indexer.index_documents(sample_docs)
        logger.info("✓ Documents indexed")
        
        # Test query
        logger.info("\nTesting query: 'What is Python?'")
        result = rag.query("What is Python?", k=2, generate_answer=False)  # Skip LLM for quick test
        
        logger.info(f"✓ Query successful")
        logger.info(f"  Retrieved {result['num_retrieved']} documents")
        logger.info(f"  Processing time: {result['processing_time_seconds']:.2f}s")
        
        if result['retrieved_documents']:
            logger.info(f"  Top document score: {result['retrieved_documents'][0]['score']:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ RAG system test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main quick start function."""
    print("=" * 60)
    print("RAG System Quick Start")
    print("=" * 60)
    
    # Setup database
    if not setup_database():
        print("\n✗ Setup failed. Please check the errors above.")
        return False
    
    # Test RAG system
    if not test_rag_system():
        print("\n✗ Test failed. Please check the errors above.")
        return False
    
    print("\n" + "=" * 60)
    print("✓ Quick start completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Process your dataset: python scripts/process_dataset.py --index")
    print("2. Start the API server: python -m src.api")
    print("3. Or use the main script: python main.py --mode api")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)



