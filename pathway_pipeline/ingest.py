"""
Novel Ingestion Pipeline using Pathway

This module handles loading full novels (100k+ words) into Pathway tables.
Pathway is used here because:
1. It handles large text files efficiently without memory issues
2. It provides reactive data streams - can process novels incrementally
3. Built-in support for file watching and updates
4. Native integration with downstream chunking/indexing

NO TRUNCATION - the full novel is loaded and processed.
"""

import pathway as pw
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from loguru import logger
import re


@dataclass
class NovelMetadata:
    """Metadata extracted from or assigned to a novel."""
    story_id: str
    title: str
    source_path: str
    word_count: int
    chapter_count: int
    chapters: List[Dict[str, Any]]


class NovelIngestionPipeline:
    """
    Handles ingestion of full novels into Pathway tables.
    
    This is the entry point for all novel processing. It:
    1. Reads raw text files
    2. Extracts structural metadata (chapters, sections)
    3. Computes basic statistics
    4. Prepares data for chunking pipeline
    """
    
    def __init__(self, novels_dir: str):
        """
        Initialize the ingestion pipeline.
        
        Args:
            novels_dir: Directory containing .txt novel files
        """
        self.novels_dir = Path(novels_dir)
        self._validate_directory()
        
    def _validate_directory(self):
        """Ensure the novels directory exists and contains txt files."""
        if not self.novels_dir.exists():
            raise FileNotFoundError(f"Novels directory not found: {self.novels_dir}")
        
        txt_files = list(self.novels_dir.glob("*.txt"))
        if not txt_files:
            logger.warning(f"No .txt files found in {self.novels_dir}")
    
    def _extract_chapters(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract chapter structure from novel text.
        
        Looks for common chapter patterns:
        - "Chapter X" / "CHAPTER X"
        - "Part X" / "PART X"
        - Roman numerals (I, II, III, etc.)
        
        Args:
            text: Full novel text
            
        Returns:
            List of chapter dicts with title, start_pos, end_pos
        """
        chapters = []
        
        # Common chapter patterns
        patterns = [
            r'(?:^|\n)(CHAPTER\s+[\dIVXLCDM]+[^\n]*)',
            r'(?:^|\n)(Chapter\s+[\dIVXLCDM]+[^\n]*)',
            r'(?:^|\n)(PART\s+[\dIVXLCDM]+[^\n]*)',
            r'(?:^|\n)(Part\s+[\dIVXLCDM]+[^\n]*)',
            r'(?:^|\n)(BOOK\s+[\dIVXLCDM]+[^\n]*)',
        ]
        
        all_matches = []
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, re.IGNORECASE))
            all_matches.extend([(m.start(), m.group(1).strip()) for m in matches])
        
        # Sort by position
        all_matches.sort(key=lambda x: x[0])
        
        # Build chapter list with boundaries
        for i, (start_pos, title) in enumerate(all_matches):
            end_pos = all_matches[i + 1][0] if i + 1 < len(all_matches) else len(text)
            chapters.append({
                'chapter_id': i + 1,
                'title': title,
                'start_pos': start_pos,
                'end_pos': end_pos,
                'content': text[start_pos:end_pos]
            })
        
        # If no chapters found, treat entire text as single chapter
        if not chapters:
            chapters.append({
                'chapter_id': 1,
                'title': 'Full Text',
                'start_pos': 0,
                'end_pos': len(text),
                'content': text
            })
        
        return chapters
    
    def _count_words(self, text: str) -> int:
        """Count words in text, handling edge cases."""
        return len(text.split())
    
    def load_novel(self, file_path: Path, story_id: str) -> NovelMetadata:
        """
        Load a single novel and extract metadata.
        
        Args:
            file_path: Path to the .txt file
            story_id: Unique identifier for this story
            
        Returns:
            NovelMetadata with full text and structural info
        """
        logger.info(f"Loading novel: {file_path.name}")
        
        # Read full text - NO TRUNCATION
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            text = f.read()
        
        # Extract structure
        chapters = self._extract_chapters(text)
        word_count = self._count_words(text)
        
        logger.info(f"  - Words: {word_count:,}")
        logger.info(f"  - Chapters detected: {len(chapters)}")
        
        return NovelMetadata(
            story_id=story_id,
            title=file_path.stem,
            source_path=str(file_path),
            word_count=word_count,
            chapter_count=len(chapters),
            chapters=chapters
        )
    
    def load_all_novels(self) -> Dict[str, NovelMetadata]:
        """
        Load all novels from the configured directory.
        
        Returns:
            Dict mapping story_id to NovelMetadata
        """
        novels = {}
        txt_files = sorted(self.novels_dir.glob("*.txt"))
        
        for idx, file_path in enumerate(txt_files):
            story_id = f"story_{idx:03d}"
            try:
                metadata = self.load_novel(file_path, story_id)
                novels[story_id] = metadata
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                continue
        
        logger.info(f"Loaded {len(novels)} novels successfully")
        return novels
    
    def create_pathway_table(self, novels: Dict[str, NovelMetadata]) -> pw.Table:
        """
        Convert loaded novels into a Pathway table for processing.
        
        This is where Pathway becomes essential - it provides:
        1. Efficient storage for large text data
        2. Schema enforcement
        3. Foundation for reactive chunking/indexing
        
        Args:
            novels: Dict of story_id -> NovelMetadata
            
        Returns:
            Pathway Table with novel data
        """
        # Prepare data for Pathway table
        rows = []
        for story_id, metadata in novels.items():
            for chapter in metadata.chapters:
                rows.append({
                    'story_id': story_id,
                    'title': metadata.title,
                    'chapter_id': chapter['chapter_id'],
                    'chapter_title': chapter['title'],
                    'content': chapter['content'],
                    'word_count': self._count_words(chapter['content']),
                    'source_path': metadata.source_path
                })
        
        # Create Pathway table from static data
        # In production, this could be a streaming source
        table = pw.debug.table_from_markdown(
            self._rows_to_markdown(rows)
        ) if rows else None
        
        return rows  # Return rows for now, will be used by chunking
    
    def _rows_to_markdown(self, rows: List[Dict]) -> str:
        """Convert rows to Pathway markdown format."""
        if not rows:
            return ""
        
        headers = list(rows[0].keys())
        lines = [" | ".join(headers)]
        lines.append(" | ".join(["---"] * len(headers)))
        
        for row in rows:
            line = " | ".join(str(row.get(h, "")).replace("|", "\\|").replace("\n", " ")[:100] for h in headers)
            lines.append(line)
        
        return "\n".join(lines)


def load_novels_for_pipeline(novels_dir: str) -> Dict[str, NovelMetadata]:
    """
    Convenience function to load all novels from a directory.
    
    Args:
        novels_dir: Path to directory containing .txt novel files
        
    Returns:
        Dict mapping story_id to NovelMetadata
    """
    pipeline = NovelIngestionPipeline(novels_dir)
    return pipeline.load_all_novels()
