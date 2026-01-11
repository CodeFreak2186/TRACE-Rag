"""
Embedding Model Interface

This module provides embedding generation for:
- Novel chunks (for indexing)
- Claims (for retrieval queries)

Model choice: sentence-transformers/all-MiniLM-L6-v2
- 384 dimensions
- Fast inference
- Good semantic similarity
- Open source, no API costs

Caching is used to avoid recomputing embeddings.
"""

from typing import List, Optional, Union
import numpy as np
from pathlib import Path
from loguru import logger
import hashlib
import json

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    logger.warning("sentence-transformers not installed, using mock embeddings")

try:
    from diskcache import Cache
    HAS_DISKCACHE = True
except ImportError:
    HAS_DISKCACHE = False


class EmbeddingModel:
    """
    Wrapper for embedding model with caching.
    
    Features:
    - Lazy model loading
    - Disk caching for embeddings
    - Batch processing
    - Fallback for missing dependencies
    """
    
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    DEFAULT_DIM = 384
    
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
        device: Optional[str] = None
    ):
        """
        Initialize the embedding model.
        
        Args:
            model_name: HuggingFace model name or path
            cache_dir: Directory for embedding cache
            use_cache: Whether to use disk caching
            device: Device to run model on ('cuda', 'cpu', etc.)
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._dimension = None
        
        # Setup cache
        self.use_cache = use_cache and HAS_DISKCACHE
        self._cache = None
        if self.use_cache and cache_dir:
            cache_path = Path(cache_dir)
            cache_path.mkdir(parents=True, exist_ok=True)
            self._cache = Cache(str(cache_path))
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            self._load_model()
        return self._model
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        if self._dimension is None:
            # Get dimension from model
            _ = self.model  # Ensure loaded
        return self._dimension or self.DEFAULT_DIM
    
    def _load_model(self):
        """Load the embedding model."""
        if not HAS_SENTENCE_TRANSFORMERS:
            logger.warning("Using mock embeddings (sentence-transformers not available)")
            self._dimension = self.DEFAULT_DIM
            return
        
        logger.info(f"Loading embedding model: {self.model_name}")
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
            # Get dimension from a test embedding
            test_emb = self._model.encode(["test"])
            self._dimension = test_emb.shape[1]
            logger.info(f"Embedding dimension: {self._dimension}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._model = None
            self._dimension = self.DEFAULT_DIM
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(
            f"{self.model_name}:{text}".encode()
        ).hexdigest()
    
    def _mock_embedding(self, text: str) -> np.ndarray:
        """Generate mock embedding when model unavailable."""
        # Create deterministic embedding based on text hash
        np.random.seed(hash(text) % (2**32))
        return np.random.randn(self.DEFAULT_DIM).astype(np.float32)
    
    def encode(
        self,
        text: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            text: Single text or list of texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            
        Returns:
            Numpy array of embeddings (N x dimension)
        """
        # Handle single text
        if isinstance(text, str):
            texts = [text]
            single = True
        else:
            texts = text
            single = False
        
        embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        # Check cache
        for i, t in enumerate(texts):
            if self.use_cache and self._cache:
                key = self._get_cache_key(t)
                cached = self._cache.get(key)
                if cached is not None:
                    embeddings.append((i, np.array(cached)))
                    continue
            uncached_texts.append(t)
            uncached_indices.append(i)
        
        # Generate new embeddings
        if uncached_texts:
            if self._model is not None or HAS_SENTENCE_TRANSFORMERS:
                new_embeddings = self.model.encode(
                    uncached_texts,
                    batch_size=batch_size,
                    show_progress_bar=show_progress
                )
            else:
                # Mock embeddings
                new_embeddings = np.stack([
                    self._mock_embedding(t) for t in uncached_texts
                ])
            
            # Cache and store
            for i, (idx, t) in enumerate(zip(uncached_indices, uncached_texts)):
                emb = new_embeddings[i]
                if self.use_cache and self._cache:
                    key = self._get_cache_key(t)
                    self._cache.set(key, emb.tolist())
                embeddings.append((idx, emb))
        
        # Sort by original index and stack
        embeddings.sort(key=lambda x: x[0])
        result = np.stack([e[1] for e in embeddings])
        
        if single:
            return result[0]
        return result
    
    def encode_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[np.ndarray]:
        """
        Encode texts in batches, returning list of embeddings.
        
        Args:
            texts: List of texts
            batch_size: Batch size
            
        Returns:
            List of embedding arrays
        """
        embeddings = self.encode(texts, batch_size=batch_size)
        return [embeddings[i] for i in range(len(texts))]
    
    def similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score
        """
        emb1 = self.encode(text1)
        emb2 = self.encode(text2)
        
        # Cosine similarity
        return float(np.dot(emb1, emb2) / (
            np.linalg.norm(emb1) * np.linalg.norm(emb2)
        ))


def get_embedding_model(
    model_name: Optional[str] = None,
    cache_dir: Optional[str] = None
) -> EmbeddingModel:
    """
    Factory function to get embedding model.
    
    Args:
        model_name: Model name (default: all-MiniLM-L6-v2)
        cache_dir: Cache directory path
        
    Returns:
        Configured EmbeddingModel instance
    """
    return EmbeddingModel(
        model_name=model_name or EmbeddingModel.DEFAULT_MODEL,
        cache_dir=cache_dir,
        use_cache=cache_dir is not None
    )
