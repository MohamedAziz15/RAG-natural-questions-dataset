"""Example usage of the RAG system."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_system import RAGSystem, ConversationContext
from src.indexing import DocumentIndexer
from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore
from src.dataset_processor import DatasetProcessor


def example_basic_query():
    """Example: Basic query without indexing."""
    print("=" * 50)
    print("Example 1: Basic Query")
    print("=" * 50)
    
    # Initialize RAG system
    rag = RAGSystem()
    
    # Add some sample documents
    indexer = DocumentIndexer(rag.embedding_model, rag.vector_store)
    
    sample_docs = [
        {
            'content': 'Python is a high-level programming language known for its simplicity and readability.',
            'metadata': {'domain': 'technology', 'topic': 'programming'}
        },
        {
            'content': 'Machine learning is a subset of artificial intelligence that enables systems to learn from data.',
            'metadata': {'domain': 'technology', 'topic': 'AI'}
        },
        {
            'content': 'The Eiffel Tower is located in Paris, France and was completed in 1889.',
            'metadata': {'domain': 'geography', 'topic': 'landmarks'}
        }
    ]
    
    print("Indexing sample documents...")
    indexer.index_documents(sample_docs)
    
    # Query
    print("\nQuerying: 'What is Python?'")
    result = rag.query("What is Python?", k=2, generate_answer=True)
    
    print(f"\nAnswer: {result['answer']}")
    print(f"Confidence: {result['confidence_score']:.2f}")
    print(f"Retrieved {result['num_retrieved']} documents")
    print(f"Processing time: {result['processing_time_seconds']:.2f}s")


def example_conversation():
    """Example: Multi-turn conversation."""
    print("\n" + "=" * 50)
    print("Example 2: Multi-turn Conversation")
    print("=" * 50)
    
    rag = RAGSystem()
    
    # Create conversation context
    context = ConversationContext()
    context.messages = [
        {'role': 'user', 'content': 'What is machine learning?'},
        {'role': 'assistant', 'content': 'Machine learning is a subset of AI...'}
    ]
    
    # Follow-up query
    print("Follow-up query: 'Tell me more about that'")
    result = rag.query(
        "Tell me more about that",
        conversation_context=context,
        generate_answer=True
    )
    
    print(f"\nAnswer: {result['answer']}")
    print(f"Confidence: {result['confidence_score']:.2f}")


def example_batch_processing():
    """Example: Batch query processing."""
    print("\n" + "=" * 50)
    print("Example 3: Batch Processing")
    print("=" * 50)
    
    rag = RAGSystem()
    
    queries = [
        "What is Python?",
        "What is machine learning?",
        "Where is the Eiffel Tower?"
    ]
    
    print(f"Processing {len(queries)} queries in batch...")
    results = rag.batch_query(queries, k=2)
    
    for i, (query, result) in enumerate(zip(queries, results), 1):
        print(f"\nQuery {i}: {query}")
        print(f"  Retrieved: {result['num_retrieved']} documents")
        print(f"  Processing time: {result['processing_time_seconds']:.2f}s")


def example_dataset_processing():
    """Example: Process dataset."""
    print("\n" + "=" * 50)
    print("Example 4: Dataset Processing")
    print("=" * 50)
    
    processor = DatasetProcessor()
    
    # This would process the actual dataset
    # For demo, we'll just show the structure
    print("Dataset processor initialized")
    print("Use processor.process_dataset(df) to process a DataFrame")
    print("Use processor.process_and_save() to process and save to JSON")


if __name__ == "__main__":
    print("RAG System Examples")
    print("=" * 50)
    
    try:
        # Note: These examples require the system to be set up
        # Uncomment to run:
        
        # example_basic_query()
        # example_conversation()
        # example_batch_processing()
        # example_dataset_processing()
        
        print("\nExamples are commented out. Uncomment to run.")
        print("Make sure to:")
        print("1. Set up your .env file with API keys")
        print("2. Initialize the database")
        print("3. Index some documents first")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the system is properly set up first.")



