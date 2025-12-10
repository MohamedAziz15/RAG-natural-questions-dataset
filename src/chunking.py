from typing import List, Dict, Optional
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""
    text: str
    start_index: int
    end_index: int
    chunk_id: int
    metadata: Optional[Dict] = None


class TextChunker:
    """Text chunking with various strategies."""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        """Initialize chunker.
        
        Args:
            chunk_size: Maximum number of characters per chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_by_characters(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """Chunk text by character count.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]
            
            chunks.append(Chunk(
                text=chunk_text,
                start_index=start,
                end_index=end,
                chunk_id=chunk_id,
                metadata=metadata or {}
            ))
            
            start = end - self.chunk_overlap
            chunk_id += 1
        
        return chunks
    
    def chunk_by_sentences(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """Chunk text by sentences, respecting chunk size.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        # Split by sentences (simple regex-based)
        sentence_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_pattern, text)
        
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_id = 0
        start_index = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            
            # If adding this sentence would exceed chunk size, finalize current chunk
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append(Chunk(
                    text=chunk_text,
                    start_index=start_index,
                    end_index=start_index + len(chunk_text),
                    chunk_id=chunk_id,
                    metadata=metadata or {}
                ))
                
                # Start new chunk with overlap
                overlap_text = ' '.join(current_chunk[-2:]) if len(current_chunk) >= 2 else current_chunk[-1]
                overlap_length = len(overlap_text)
                start_index = start_index + len(chunk_text) - overlap_length
                current_chunk = [overlap_text] if overlap_length < self.chunk_overlap else []
                current_length = len(overlap_text) if current_length > self.chunk_overlap else 0
                chunk_id += 1
            
            current_chunk.append(sentence)
            current_length += sentence_length + 1  # +1 for space
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append(Chunk(
                text=chunk_text,
                start_index=start_index,
                end_index=start_index + len(chunk_text),
                chunk_id=chunk_id,
                metadata=metadata or {}
            ))
        
        return chunks
    
    def chunk_by_paragraphs(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        """Chunk text by paragraphs.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        paragraphs = text.split('\n\n')
        chunks = []
        chunk_id = 0
        start_index = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If paragraph is too long, split it further
            if len(para) > self.chunk_size:
                sub_chunks = self.chunk_by_sentences(para, metadata)
                for sub_chunk in sub_chunks:
                    sub_chunk.start_index += start_index
                    sub_chunk.end_index += start_index
                    sub_chunk.chunk_id = chunk_id
                    chunks.append(sub_chunk)
                    chunk_id += 1
                    start_index = sub_chunk.end_index
            else:
                chunks.append(Chunk(
                    text=para,
                    start_index=start_index,
                    end_index=start_index + len(para),
                    chunk_id=chunk_id,
                    metadata=metadata or {}
                ))
                start_index += len(para) + 2  # +2 for \n\n
                chunk_id += 1
        
        return chunks
    
    def chunk(self, text: str, strategy: str = "sentences", metadata: Optional[Dict] = None) -> List[Chunk]:
        """Chunk text using specified strategy.
        
        Args:
            text: Text to chunk
            strategy: Chunking strategy ('characters', 'sentences', 'paragraphs')
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        if strategy == "characters":
            return self.chunk_by_characters(text, metadata)
        elif strategy == "sentences":
            return self.chunk_by_sentences(text, metadata)
        elif strategy == "paragraphs":
            return self.chunk_by_paragraphs(text, metadata)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")



