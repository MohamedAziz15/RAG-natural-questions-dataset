import logging
import pandas as pd
import os
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

from src.preprocessing import TextPreprocessor, detect_question_type, estimate_difficulty, detect_domain
from src.chunking import TextChunker, Chunk
from src.config import settings

logger = logging.getLogger(__name__)


class DatasetProcessor:
    """Process Natural Questions dataset for RAG."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """Initialize dataset processor.
        
        Args:
            chunk_size: Chunk size for text chunking
            chunk_overlap: Chunk overlap for text chunking
        """
        self.preprocessor = TextPreprocessor()
        self.chunker = TextChunker(
            chunk_size=chunk_size or settings.chunk_size,
            chunk_overlap=chunk_overlap or settings.chunk_overlap
        )
    
    def load_dataset(self, filepath: str) -> pd.DataFrame:
        """Load dataset from CSV file.
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame with dataset
        """
        logger.info(f"Loading dataset from {filepath}")
        try:
            # Try reading in chunks if file is large
            if os.path.getsize(filepath) > 100 * 1024 * 1024:  # > 100MB
                logger.info("Large file detected, reading in chunks...")
                chunks = []
                for chunk in pd.read_csv(filepath, chunksize=10000):
                    chunks.append(chunk)
                df = pd.concat(chunks, ignore_index=True)
            else:
                df = pd.read_csv(filepath)
            
            logger.info(f"Loaded {len(df)} rows from dataset")
            return df
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    def process_qa_pair(self, question: str, answer: str, 
                       row_metadata: Optional[Dict] = None) -> List[Dict]:
        """Process a single question-answer pair.
        
        Args:
            question: Question text
            answer: Answer text
            row_metadata: Additional metadata from dataset row
            
        Returns:
            List of processed chunks with metadata
        """
        # Preprocess
        processed_question = self.preprocessor.preprocess(question, correct_grammar=False)
        processed_answer = self.preprocessor.preprocess(answer, correct_grammar=False)
        
        # Detect metadata
        question_type = detect_question_type(processed_question)
        difficulty = estimate_difficulty(processed_question, processed_answer)
        domain = detect_domain(processed_question + " " + processed_answer)
        
        # Combine question and answer for chunking
        combined_text = f"{processed_question}\n\n{processed_answer}"
        
        # Chunk the text
        chunks = self.chunker.chunk(combined_text, strategy="sentences")
        
        # Enrich chunks with metadata
        processed_chunks = []
        for chunk in chunks:
            chunk_metadata = {
                'question': processed_question,
                'answer': processed_answer,
                'question_type': question_type,
                'domain': domain,
                'difficulty': difficulty,
                'chunk_id': chunk.chunk_id,
                'start_index': chunk.start_index,
                'end_index': chunk.end_index,
                **(row_metadata or {}),
                **(chunk.metadata or {})
            }
            
            processed_chunks.append({
                'content': chunk.text,
                'metadata': chunk_metadata
            })
        
        return processed_chunks
    
    def process_dataset(self, df: pd.DataFrame, 
                       question_col: str = "question",
                       answer_col: str = "answer",
                       max_rows: Optional[int] = None,
                       correct_grammar: bool = False) -> List[Dict]:
        """Process entire dataset.
        
        Args:
            df: DataFrame with dataset
            question_col: Name of question column
            answer_col: Name of answer column
            max_rows: Maximum number of rows to process (None for all)
            correct_grammar: Whether to apply grammar correction (slow)
            
        Returns:
            List of processed chunks
        """
        logger.info(f"Processing dataset with {len(df)} rows")
        
        # Validate columns
        if question_col not in df.columns:
            raise ValueError(f"Question column '{question_col}' not found in dataset")
        if answer_col not in df.columns:
            raise ValueError(f"Answer column '{answer_col}' not found in dataset")
        
        # Limit rows if specified
        if max_rows:
            df = df.head(max_rows)
        
        all_chunks = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing dataset"):
            try:
                question = str(row[question_col]) if pd.notna(row[question_col]) else ""
                answer = str(row[answer_col]) if pd.notna(row[answer_col]) else ""
                
                if not question or not answer:
                    continue
                
                # Get additional metadata from row
                row_metadata = {
                    'row_id': int(idx),
                    **{col: str(row[col]) for col in df.columns 
                       if col not in [question_col, answer_col] and pd.notna(row[col])}
                }
                
                chunks = self.process_qa_pair(question, answer, row_metadata)
                all_chunks.extend(chunks)
                
            except Exception as e:
                logger.warning(f"Error processing row {idx}: {e}")
                continue
        
        logger.info(f"Processed {len(all_chunks)} chunks from {len(df)} rows")
        return all_chunks
    
    def process_and_save(self, input_filepath: str, output_filepath: str,
                        question_col: str = "question",
                        answer_col: str = "answer",
                        max_rows: Optional[int] = None):
        """Process dataset and save to JSON.
        
        Args:
            input_filepath: Path to input CSV
            output_filepath: Path to output JSON
            question_col: Name of question column
            answer_col: Name of answer column
            max_rows: Maximum number of rows to process
        """
        import json
        
        df = self.load_dataset(input_filepath)
        chunks = self.process_dataset(df, question_col, answer_col, max_rows)
        
        # Save to JSON
        with open(output_filepath, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(chunks)} processed chunks to {output_filepath}")



