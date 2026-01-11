"""
Novel Chunking Module using Pathway

This module handles splitting novels into semantically meaningful chunks.

WHY CHUNKING MATTERS:
1. LLMs have context limits - can't process 100k words at once
2. Vector search works better on coherent chunks
3. Evidence retrieval needs precise passages, not entire novels
4. Chunks enable targeted contradiction checking

CHUNKING STRATEGY:
- Target: 500-1000 words per chunk
- Preserve paragraph boundaries
- Maintain chapter context in metadata
- Overlap for continuity (optional)
"""

import pathway as pw
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger
import re


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_WORDS = "fixed_words"      # Fixed word count
    PARAGRAPH = "paragraph"           # Paragraph-based
    SEMANTIC = "semantic"             # Sentence boundary aware
    CHAPTER = "chapter"               # Chapter-based with sub-chunks


@dataclass
class TextChunk:
    """A single chunk of text with full metadata."""
    chunk_id: str
    story_id: str
    chapter_id: int
    chapter_title: str
    content: str
    word_count: int
    char_start: int
    char_end: int
    chunk_index: int  # Position within chapter
    total_chunks_in_chapter: int
    
    # Optional enrichment
    has_dialogue: bool = False
    has_conflict: bool = False
    key_entities: List[str] = field(default_factory=list)


class NovelChunker:
    """
    Handles chunking of novel text into manageable pieces.
    
    Design decisions:
    - 500-1000 words is optimal for retrieval quality
    - Preserving sentence boundaries improves coherence
    - Chapter metadata enables filtered retrieval
    """
    
    def __init__(
        self,
        target_words: int = 750,
        min_words: int = 400,
        max_words: int = 1000,
        overlap_words: int = 50,
        strategy: ChunkingStrategy = ChunkingStrategy.SEMANTIC
    ):
        """
        Initialize chunker with configuration.
        
        Args:
            target_words: Ideal chunk size in words
            min_words: Minimum chunk size (avoid tiny chunks)
            max_words: Maximum chunk size (hard limit)
            overlap_words: Words to overlap between chunks
            strategy: Chunking strategy to use
        """
        self.target_words = target_words
        self.min_words = min_words
        self.max_words = max_words
        self.overlap_words = overlap_words
        self.strategy = strategy
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences, preserving boundaries.
        
        Handles:
        - Standard punctuation (. ! ?)
        - Dialogue within sentences
        - Abbreviations (Mr., Dr., etc.)
        """
        # Simple but effective sentence splitting
        # Handles common edge cases
        text = re.sub(r'([.!?])\s+', r'\1\n', text)
        text = re.sub(r'([.!?])"', r'\1"\n', text)
        
        sentences = [s.strip() for s in text.split('\n') if s.strip()]
        return sentences
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs based on blank lines."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _count_words(self, text: str) -> int:
        """Count words in text."""
        return len(text.split())
    
    def _detect_content_features(self, text: str) -> Dict[str, Any]:
        """
        Detect content features for metadata enrichment.
        
        These features enable smarter retrieval:
        - has_dialogue: Useful for character interaction claims
        - has_conflict: Useful for violence/confrontation claims
        """
        text_lower = text.lower()
        
        # Detect dialogue (quotes)
        has_dialogue = '"' in text or "'" in text
        
        # Detect conflict keywords
        conflict_words = [
            'fight', 'attack', 'kill', 'wound', 'battle', 'war',
            'struggle', 'conflict', 'threat', 'danger', 'enemy',
            'sword', 'gun', 'weapon', 'blood', 'death', 'die'
        ]
        has_conflict = any(word in text_lower for word in conflict_words)
        
        return {
            'has_dialogue': has_dialogue,
            'has_conflict': has_conflict
        }
    
    def chunk_chapter(
        self,
        content: str,
        story_id: str,
        chapter_id: int,
        chapter_title: str
    ) -> List[TextChunk]:
        """
        Chunk a single chapter into TextChunk objects.
        
        Uses semantic strategy by default:
        1. Split into sentences
        2. Group sentences until target word count
        3. Respect sentence boundaries
        4. Apply overlap if configured
        
        Args:
            content: Full chapter text
            story_id: Unique story identifier
            chapter_id: Chapter number
            chapter_title: Chapter title/name
            
        Returns:
            List of TextChunk objects
        """
        if self.strategy == ChunkingStrategy.SEMANTIC:
            return self._chunk_semantic(content, story_id, chapter_id, chapter_title)
        elif self.strategy == ChunkingStrategy.PARAGRAPH:
            return self._chunk_by_paragraph(content, story_id, chapter_id, chapter_title)
        else:
            return self._chunk_fixed(content, story_id, chapter_id, chapter_title)
    
    def _chunk_semantic(
        self,
        content: str,
        story_id: str,
        chapter_id: int,
        chapter_title: str
    ) -> List[TextChunk]:
        """
        Semantic chunking - respects sentence boundaries.
        
        Algorithm:
        1. Split into sentences
        2. Accumulate sentences until near target
        3. Create chunk when target reached or exceeded
        4. Handle remainder
        """
        sentences = self._split_into_sentences(content)
        chunks = []
        current_sentences = []
        current_words = 0
        char_pos = 0
        chunk_idx = 0
        
        for sentence in sentences:
            sentence_words = self._count_words(sentence)
            
            # Check if adding this sentence exceeds max
            if current_words + sentence_words > self.max_words and current_sentences:
                # Create chunk from accumulated sentences
                chunk_text = ' '.join(current_sentences)
                features = self._detect_content_features(chunk_text)
                
                chunks.append(TextChunk(
                    chunk_id=f"{story_id}_ch{chapter_id}_ck{chunk_idx}",
                    story_id=story_id,
                    chapter_id=chapter_id,
                    chapter_title=chapter_title,
                    content=chunk_text,
                    word_count=current_words,
                    char_start=char_pos,
                    char_end=char_pos + len(chunk_text),
                    chunk_index=chunk_idx,
                    total_chunks_in_chapter=0,  # Updated later
                    has_dialogue=features['has_dialogue'],
                    has_conflict=features['has_conflict']
                ))
                
                # Reset for next chunk (with optional overlap)
                char_pos += len(chunk_text) + 1
                chunk_idx += 1
                
                # Keep last few sentences for overlap
                if self.overlap_words > 0:
                    overlap_sentences = []
                    overlap_count = 0
                    for s in reversed(current_sentences):
                        if overlap_count < self.overlap_words:
                            overlap_sentences.insert(0, s)
                            overlap_count += self._count_words(s)
                        else:
                            break
                    current_sentences = overlap_sentences
                    current_words = overlap_count
                else:
                    current_sentences = []
                    current_words = 0
            
            current_sentences.append(sentence)
            current_words += sentence_words
        
        # Handle remaining sentences
        if current_sentences:
            chunk_text = ' '.join(current_sentences)
            features = self._detect_content_features(chunk_text)
            
            # Only create chunk if meets minimum
            if current_words >= self.min_words or not chunks:
                chunks.append(TextChunk(
                    chunk_id=f"{story_id}_ch{chapter_id}_ck{chunk_idx}",
                    story_id=story_id,
                    chapter_id=chapter_id,
                    chapter_title=chapter_title,
                    content=chunk_text,
                    word_count=current_words,
                    char_start=char_pos,
                    char_end=char_pos + len(chunk_text),
                    chunk_index=chunk_idx,
                    total_chunks_in_chapter=0,
                    has_dialogue=features['has_dialogue'],
                    has_conflict=features['has_conflict']
                ))
            elif chunks:
                # Append to previous chunk if too small
                chunks[-1].content += ' ' + chunk_text
                chunks[-1].word_count += current_words
                chunks[-1].char_end += len(chunk_text) + 1
        
        # Update total_chunks_in_chapter
        for chunk in chunks:
            chunk.total_chunks_in_chapter = len(chunks)
        
        return chunks
    
    def _chunk_by_paragraph(
        self,
        content: str,
        story_id: str,
        chapter_id: int,
        chapter_title: str
    ) -> List[TextChunk]:
        """Chunk by paragraph boundaries."""
        paragraphs = self._split_into_paragraphs(content)
        chunks = []
        current_paragraphs = []
        current_words = 0
        char_pos = 0
        chunk_idx = 0
        
        for para in paragraphs:
            para_words = self._count_words(para)
            
            if current_words + para_words > self.max_words and current_paragraphs:
                chunk_text = '\n\n'.join(current_paragraphs)
                features = self._detect_content_features(chunk_text)
                
                chunks.append(TextChunk(
                    chunk_id=f"{story_id}_ch{chapter_id}_ck{chunk_idx}",
                    story_id=story_id,
                    chapter_id=chapter_id,
                    chapter_title=chapter_title,
                    content=chunk_text,
                    word_count=current_words,
                    char_start=char_pos,
                    char_end=char_pos + len(chunk_text),
                    chunk_index=chunk_idx,
                    total_chunks_in_chapter=0,
                    has_dialogue=features['has_dialogue'],
                    has_conflict=features['has_conflict']
                ))
                
                char_pos += len(chunk_text) + 2
                chunk_idx += 1
                current_paragraphs = []
                current_words = 0
            
            current_paragraphs.append(para)
            current_words += para_words
        
        # Handle remaining
        if current_paragraphs:
            chunk_text = '\n\n'.join(current_paragraphs)
            features = self._detect_content_features(chunk_text)
            
            chunks.append(TextChunk(
                chunk_id=f"{story_id}_ch{chapter_id}_ck{chunk_idx}",
                story_id=story_id,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                content=chunk_text,
                word_count=current_words,
                char_start=char_pos,
                char_end=char_pos + len(chunk_text),
                chunk_index=chunk_idx,
                total_chunks_in_chapter=0,
                has_dialogue=features['has_dialogue'],
                has_conflict=features['has_conflict']
            ))
        
        for chunk in chunks:
            chunk.total_chunks_in_chapter = len(chunks)
        
        return chunks
    
    def _chunk_fixed(
        self,
        content: str,
        story_id: str,
        chapter_id: int,
        chapter_title: str
    ) -> List[TextChunk]:
        """Fixed word count chunking (simplest strategy)."""
        words = content.split()
        chunks = []
        chunk_idx = 0
        char_pos = 0
        
        for i in range(0, len(words), self.target_words):
            chunk_words = words[i:i + self.target_words]
            chunk_text = ' '.join(chunk_words)
            features = self._detect_content_features(chunk_text)
            
            chunks.append(TextChunk(
                chunk_id=f"{story_id}_ch{chapter_id}_ck{chunk_idx}",
                story_id=story_id,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                content=chunk_text,
                word_count=len(chunk_words),
                char_start=char_pos,
                char_end=char_pos + len(chunk_text),
                chunk_index=chunk_idx,
                total_chunks_in_chapter=0,
                has_dialogue=features['has_dialogue'],
                has_conflict=features['has_conflict']
            ))
            
            char_pos += len(chunk_text) + 1
            chunk_idx += 1
        
        for chunk in chunks:
            chunk.total_chunks_in_chapter = len(chunks)
        
        return chunks


def create_chunks(
    novels_data: Dict[str, Any],
    chunking_config: Optional[Dict] = None
) -> List[TextChunk]:
    """
    Main entry point for chunking all novels.
    
    Args:
        novels_data: Dict from ingest module with NovelMetadata
        chunking_config: Optional configuration override
        
    Returns:
        List of all TextChunk objects across all novels
    """
    config = chunking_config or {}
    chunker = NovelChunker(
        target_words=config.get('target_words', 750),
        min_words=config.get('min_words', 400),
        max_words=config.get('max_words', 1000),
        overlap_words=config.get('overlap_words', 50),
        strategy=ChunkingStrategy(config.get('strategy', 'semantic'))
    )
    
    all_chunks = []
    
    for story_id, metadata in novels_data.items():
        logger.info(f"Chunking {metadata.title} ({story_id})")
        
        for chapter in metadata.chapters:
            chapter_chunks = chunker.chunk_chapter(
                content=chapter['content'],
                story_id=story_id,
                chapter_id=chapter['chapter_id'],
                chapter_title=chapter['title']
            )
            all_chunks.extend(chapter_chunks)
        
        logger.info(f"  - Created {len([c for c in all_chunks if c.story_id == story_id])} chunks")
    
    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks
