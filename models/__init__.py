"""
Models Module

This module provides interfaces to:
- Embedding models (for vector search)
- LLM models (for claim extraction and analysis)

Design principle:
- Models are TOOLS, not decision makers
- Outputs are structured and validated
- Fallbacks exist for API failures
"""

from .embeddings import EmbeddingModel, get_embedding_model
from .llm_interface import LLMInterface, get_llm_interface

__all__ = [
    'EmbeddingModel',
    'get_embedding_model',
    'LLMInterface', 
    'get_llm_interface'
]
