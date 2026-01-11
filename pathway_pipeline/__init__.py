"""
Pathway Pipeline Module

This module handles all Pathway-based operations for long-context novel processing:
- Ingestion: Loading full novels without truncation
- Chunking: Splitting into semantically meaningful chunks
- Indexing: Building vector indices for retrieval
- Retrieval: Smart evidence retrieval per claim

WHY PATHWAY?
1. Designed for streaming/large data - handles 100k+ word novels efficiently
2. Built-in vector indexing - no external vector DB needed
3. Reactive pipelines - can update index as data changes
4. Satisfies hackathon requirement for meaningful Pathway usage
"""

from .ingest import NovelIngestionPipeline
from .chunk import ChunkingStrategy, create_chunks
from .index import VectorIndexBuilder
from .retrieve import EvidenceRetriever

__all__ = [
    'NovelIngestionPipeline',
    'ChunkingStrategy', 
    'create_chunks',
    'VectorIndexBuilder',
    'EvidenceRetriever'
]
