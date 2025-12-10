"""Script to process and index the Natural Questions dataset."""
import sys
import os
import logging
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset_processor import DatasetProcessor
from src.indexing import DocumentIndexer
from src.embeddings import EmbeddingModel
from src.vector_store import FAISSVectorStore
from src.config import settings

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Process and index Natural Questions dataset")
    parser.add_argument("--input", type=str, default=f"{settings.dataset_path}/Natural-Questions-Base.csv",
                       help="Input CSV file path")
    parser.add_argument("--output", type=str, default="./data/processed_chunks.json",
                       help="Output JSON file for processed chunks")
    parser.add_argument("--question-col", type=str, default="question",
                       help="Question column name")
    parser.add_argument("--answer-col", type=str, default="answer",
                       help="Answer column name")
    parser.add_argument("--max-rows", type=int, default=None,
                       help="Maximum number of rows to process")
    parser.add_argument("--index", action="store_true",
                       help="Index documents after processing")
    parser.add_argument("--index-path", type=str, default="./data/faiss_index",
                       help="Path to save FAISS index")
    
    args = parser.parse_args()
    
    logger.info("Starting dataset processing...")
    
    # Initialize processor
    processor = DatasetProcessor()
    
    # Load dataset
    logger.info(f"Loading dataset from {args.input}")
    df = processor.load_dataset(args.input)
    
    # Process dataset
    logger.info("Processing dataset...")
    chunks = processor.process_dataset(
        df,
        question_col=args.question_col,
        answer_col=args.answer_col,
        max_rows=args.max_rows
    )
    
    # Save processed chunks
    import json
    logger.info(f"Saving {len(chunks)} processed chunks to {args.output}")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Processing complete. Processed {len(chunks)} chunks from {len(df)} rows")
    
    # Index documents if requested
    if args.index:
        logger.info("Starting document indexing...")
        
        # Initialize components
        embedding_model = EmbeddingModel()
        vector_store = FAISSVectorStore(dimension=embedding_model.get_dimension())
        indexer = DocumentIndexer(embedding_model, vector_store)
        
        # Index documents
        indexed_count = indexer.index_documents(chunks)
        logger.info(f"Indexed {indexed_count} documents")
        
        # Save index
        logger.info(f"Saving index to {args.index_path}")
        os.makedirs(os.path.dirname(args.index_path), exist_ok=True)
        indexer.save_index(args.index_path)
        
        # Print stats
        stats = indexer.get_index_stats()
        logger.info(f"Index statistics: {stats}")


if __name__ == "__main__":
    main()



