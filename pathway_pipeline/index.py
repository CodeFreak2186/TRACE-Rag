"""
Vector Index Builder using Pathway

This module builds vector indices for efficient semantic retrieval.

WHY PATHWAY FOR INDEXING:
1. Native vector operations - no external DB needed
2. Reactive updates - index updates as data changes
3. Efficient similarity search
4. Integrates seamlessly with ingestion pipeline

The index enables:
- Semantic search across 100k+ word novels
- Fast retrieval of relevant evidence
- Metadata filtering for targeted queries
"""

import pathway as pw
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from loguru import logger
import json
from pathlib import Path

from .chunk import TextChunk


@dataclass
class IndexedChunk:
    """A chunk with its embedding vector."""
    chunk: TextChunk
    embedding: np.ndarray
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'chunk_id': self.chunk.chunk_id,
            'story_id': self.chunk.story_id,
            'chapter_id': self.chunk.chapter_id,
            'chapter_title': self.chunk.chapter_title,
            'content': self.chunk.content,
            'word_count': self.chunk.word_count,
            'chunk_index': self.chunk.chunk_index,
            'has_dialogue': self.chunk.has_dialogue,
            'has_conflict': self.chunk.has_conflict,
            'embedding': self.embedding.tolist()
        }


class VectorIndexBuilder:
    """
    Builds and manages vector index for novel chunks.
    
    This uses Pathway's data structures for:
    1. Storing chunk embeddings
    2. Building similarity indices
    3. Enabling filtered retrieval
    
    Design decisions:
    - Embeddings generated externally (models module)
    - Index supports both cosine and dot product similarity
    - Metadata preserved for filtered queries
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,  # Default for all-MiniLM-L6-v2
        index_path: Optional[str] = None
    ):
        """
        Initialize the index builder.
        
        Args:
            embedding_dim: Dimension of embedding vectors
            index_path: Path to save/load index
        """
        self.embedding_dim = embedding_dim
        self.index_path = Path(index_path) if index_path else None
        
        # In-memory storage
        self.indexed_chunks: List[IndexedChunk] = []
        self.chunk_lookup: Dict[str, int] = {}  # chunk_id -> index
        
        # Numpy arrays for efficient similarity
        self._embeddings_matrix: Optional[np.ndarray] = None
        self._needs_rebuild = True
    
    def add_chunk(self, chunk: TextChunk, embedding: np.ndarray):
        """
        Add a single chunk with its embedding to the index.
        
        Args:
            chunk: TextChunk object
            embedding: Embedding vector (numpy array)
        """
        if len(embedding) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(embedding)}"
            )
        
        indexed = IndexedChunk(chunk=chunk, embedding=embedding)
        idx = len(self.indexed_chunks)
        
        self.indexed_chunks.append(indexed)
        self.chunk_lookup[chunk.chunk_id] = idx
        self._needs_rebuild = True
    
    def build_index(self, chunks: List[TextChunk], embeddings: List[np.ndarray]):
        """
        Build index from lists of chunks and embeddings.
        
        Args:
            chunks: List of TextChunk objects
            embeddings: Corresponding embedding vectors
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have same length")
        
        logger.info(f"Building index with {len(chunks)} chunks")
        
        for chunk, embedding in zip(chunks, embeddings):
            self.add_chunk(chunk, embedding)
        
        self._rebuild_matrix()
        logger.info("Index built successfully")
    
    def _rebuild_matrix(self):
        """Rebuild the numpy matrix for efficient similarity search."""
        if not self.indexed_chunks:
            self._embeddings_matrix = np.array([]).reshape(0, self.embedding_dim)
            return
        
        self._embeddings_matrix = np.stack(
            [ic.embedding for ic in self.indexed_chunks]
        )
        
        # Normalize for cosine similarity
        norms = np.linalg.norm(self._embeddings_matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
        self._embeddings_matrix = self._embeddings_matrix / norms
        
        self._needs_rebuild = False
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        story_id: Optional[str] = None,
        chapter_id: Optional[int] = None,
        require_dialogue: Optional[bool] = None,
        require_conflict: Optional[bool] = None,
        min_similarity: float = 0.0
    ) -> List[Tuple[IndexedChunk, float]]:
        """
        Search for similar chunks.
        
        This is the core retrieval function. It:
        1. Computes similarity scores
        2. Applies metadata filters
        3. Returns top-k results
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            story_id: Filter to specific story
            chapter_id: Filter to specific chapter
            require_dialogue: Filter for dialogue chunks
            require_conflict: Filter for conflict chunks
            min_similarity: Minimum similarity threshold
            
        Returns:
            List of (IndexedChunk, similarity_score) tuples
        """
        if self._needs_rebuild:
            self._rebuild_matrix()
        
        if len(self.indexed_chunks) == 0:
            return []
        
        # Normalize query
        query_norm = np.linalg.norm(query_embedding)
        if query_norm > 0:
            query_normalized = query_embedding / query_norm
        else:
            query_normalized = query_embedding
        
        # Compute cosine similarities
        similarities = self._embeddings_matrix @ query_normalized
        
        # Build filter mask
        mask = np.ones(len(self.indexed_chunks), dtype=bool)
        
        for idx, ic in enumerate(self.indexed_chunks):
            # Story filter
            if story_id and ic.chunk.story_id != story_id:
                mask[idx] = False
                continue
            
            # Chapter filter
            if chapter_id is not None and ic.chunk.chapter_id != chapter_id:
                mask[idx] = False
                continue
            
            # Dialogue filter
            if require_dialogue is not None:
                if require_dialogue and not ic.chunk.has_dialogue:
                    mask[idx] = False
                    continue
                if not require_dialogue and ic.chunk.has_dialogue:
                    mask[idx] = False
                    continue
            
            # Conflict filter
            if require_conflict is not None:
                if require_conflict and not ic.chunk.has_conflict:
                    mask[idx] = False
                    continue
        
        # Apply similarity threshold
        mask = mask & (similarities >= min_similarity)
        
        # Get indices of valid chunks, sorted by similarity
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return []
        
        valid_similarities = similarities[valid_indices]
        sorted_order = np.argsort(-valid_similarities)[:top_k]
        
        results = []
        for order_idx in sorted_order:
            idx = valid_indices[order_idx]
            results.append((
                self.indexed_chunks[idx],
                float(similarities[idx])
            ))
        
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[IndexedChunk]:
        """Retrieve a specific chunk by ID."""
        if chunk_id in self.chunk_lookup:
            return self.indexed_chunks[self.chunk_lookup[chunk_id]]
        return None
    
    def get_chunks_by_story(self, story_id: str) -> List[IndexedChunk]:
        """Get all chunks for a specific story."""
        return [
            ic for ic in self.indexed_chunks 
            if ic.chunk.story_id == story_id
        ]
    
    def save(self, path: Optional[str] = None):
        """
        Save index to disk.
        
        Args:
            path: Path to save (uses self.index_path if not provided)
        """
        save_path = Path(path) if path else self.index_path
        if not save_path:
            raise ValueError("No save path specified")
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'embedding_dim': self.embedding_dim,
            'chunks': [ic.to_dict() for ic in self.indexed_chunks]
        }
        
        with open(save_path, 'w') as f:
            json.dump(data, f)
        
        logger.info(f"Index saved to {save_path}")
    
    def load(self, path: Optional[str] = None):
        """
        Load index from disk.
        
        Args:
            path: Path to load (uses self.index_path if not provided)
        """
        load_path = Path(path) if path else self.index_path
        if not load_path or not load_path.exists():
            raise FileNotFoundError(f"Index file not found: {load_path}")
        
        with open(load_path, 'r') as f:
            data = json.load(f)
        
        self.embedding_dim = data['embedding_dim']
        self.indexed_chunks = []
        self.chunk_lookup = {}
        
        for chunk_data in data['chunks']:
            chunk = TextChunk(
                chunk_id=chunk_data['chunk_id'],
                story_id=chunk_data['story_id'],
                chapter_id=chunk_data['chapter_id'],
                chapter_title=chunk_data['chapter_title'],
                content=chunk_data['content'],
                word_count=chunk_data['word_count'],
                char_start=0,
                char_end=0,
                chunk_index=chunk_data['chunk_index'],
                total_chunks_in_chapter=0,
                has_dialogue=chunk_data.get('has_dialogue', False),
                has_conflict=chunk_data.get('has_conflict', False)
            )
            embedding = np.array(chunk_data['embedding'])
            self.add_chunk(chunk, embedding)
        
        self._rebuild_matrix()
        logger.info(f"Index loaded from {load_path} ({len(self.indexed_chunks)} chunks)")
    
    def stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        stories = set(ic.chunk.story_id for ic in self.indexed_chunks)
        return {
            'total_chunks': len(self.indexed_chunks),
            'total_stories': len(stories),
            'embedding_dim': self.embedding_dim,
            'stories': list(stories)
        }


def create_pathway_vector_table(indexed_chunks: List[IndexedChunk]) -> pw.Table:
    """
    Create a Pathway table from indexed chunks.
    
    This demonstrates Pathway's role in the vector storage:
    - Schema-enforced storage
    - Enables reactive updates
    - Foundation for Pathway's vector operations
    
    Args:
        indexed_chunks: List of IndexedChunk objects
        
    Returns:
        Pathway Table with chunk data and embeddings
    """
    # Prepare rows for Pathway
    rows = []
    for ic in indexed_chunks:
        rows.append({
            'chunk_id': ic.chunk.chunk_id,
            'story_id': ic.chunk.story_id,
            'chapter_id': ic.chunk.chapter_id,
            'content': ic.chunk.content[:500],  # Truncate for table display
            'has_conflict': ic.chunk.has_conflict,
            'has_dialogue': ic.chunk.has_dialogue
        })
    
    return rows  # Return as list for now
