"""
Evidence Retrieval Module using Pathway Index

This module handles smart, claim-driven evidence retrieval.

WHY NOT NAIVE RAG:
- Naive RAG: "Give me top-10 similar chunks" → returns noise
- Our approach: "For THIS specific claim, find RELEVANT evidence"

SMART RETRIEVAL STRATEGY:
1. Analyze claim type (violence, authority, relationship, etc.)
2. Construct targeted query
3. Apply metadata filters (has_conflict, has_dialogue, etc.)
4. Retrieve only relevant passages
5. Rank by relevance to claim type, not just similarity

This is WHERE PATHWAY SHINES:
- Efficient vector search
- Metadata filtering built-in
- Handles scale of full novel
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from loguru import logger
import numpy as np

from .index import VectorIndexBuilder, IndexedChunk


class ClaimCategory(Enum):
    """Categories of claims that require different retrieval strategies."""
    VIOLENCE = "violence"           # Physical conflict, harm
    AUTHORITY = "authority"         # Power, government, hierarchy
    RELATIONSHIP = "relationship"   # Interpersonal dynamics
    BELIEF = "belief"              # Values, ideology, faith
    FEAR = "fear"                  # Phobias, anxieties
    MOTIVATION = "motivation"       # Goals, desires, drives
    CONSTRAINT = "constraint"       # Limitations, rules, boundaries
    KNOWLEDGE = "knowledge"         # What character knows/doesn't know
    TEMPORAL = "temporal"          # Timeline, sequence of events
    LOCATION = "location"          # Places, settings
    GENERAL = "general"            # Default/uncategorized


@dataclass
class RetrievedEvidence:
    """A piece of evidence retrieved for a claim."""
    chunk_id: str
    story_id: str
    chapter_id: int
    chapter_title: str
    content: str
    similarity_score: float
    relevance_score: float  # Adjusted score based on claim type
    word_count: int
    has_dialogue: bool
    has_conflict: bool
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'chunk_id': self.chunk_id,
            'story_id': self.story_id,
            'chapter_id': self.chapter_id,
            'chapter_title': self.chapter_title,
            'content': self.content,
            'similarity_score': self.similarity_score,
            'relevance_score': self.relevance_score,
            'has_dialogue': self.has_dialogue,
            'has_conflict': self.has_conflict
        }


class EvidenceRetriever:
    """
    Smart evidence retrieval system.
    
    This is NOT naive RAG. Instead, it:
    1. Understands claim categories
    2. Applies category-specific retrieval strategies
    3. Uses metadata filtering to reduce noise
    4. Weights results by relevance to claim type
    
    Example:
    - Claim about violence → prioritize conflict chunks
    - Claim about relationships → prioritize dialogue chunks
    """
    
    # Keywords associated with each claim category
    CATEGORY_KEYWORDS = {
        ClaimCategory.VIOLENCE: [
            'fight', 'attack', 'kill', 'wound', 'battle', 'war', 'hurt',
            'blood', 'weapon', 'sword', 'gun', 'death', 'murder', 'strike',
            'punch', 'kick', 'struggle', 'violent', 'aggressive'
        ],
        ClaimCategory.AUTHORITY: [
            'king', 'queen', 'ruler', 'government', 'law', 'police', 'judge',
            'power', 'command', 'order', 'control', 'authority', 'leader',
            'boss', 'master', 'servant', 'obey', 'rebel', 'rule'
        ],
        ClaimCategory.RELATIONSHIP: [
            'love', 'hate', 'friend', 'enemy', 'family', 'mother', 'father',
            'brother', 'sister', 'marry', 'divorce', 'trust', 'betray',
            'companion', 'partner', 'ally', 'rival'
        ],
        ClaimCategory.BELIEF: [
            'believe', 'faith', 'god', 'religion', 'moral', 'value', 'right',
            'wrong', 'good', 'evil', 'sacred', 'holy', 'sin', 'virtue',
            'principle', 'ideology', 'philosophy'
        ],
        ClaimCategory.FEAR: [
            'fear', 'afraid', 'terror', 'horror', 'dread', 'panic', 'anxiety',
            'nightmare', 'phobia', 'scared', 'frighten', 'worry', 'nervous'
        ],
        ClaimCategory.MOTIVATION: [
            'want', 'desire', 'goal', 'dream', 'ambition', 'seek', 'hope',
            'wish', 'need', 'drive', 'purpose', 'mission', 'quest', 'pursue'
        ],
        ClaimCategory.CONSTRAINT: [
            'cannot', 'must not', 'forbidden', 'impossible', 'limit', 'bound',
            'restrict', 'prevent', 'barrier', 'obstacle', 'rule', 'law'
        ],
        ClaimCategory.KNOWLEDGE: [
            'know', 'learn', 'discover', 'realize', 'understand', 'secret',
            'hidden', 'reveal', 'mystery', 'information', 'truth', 'lie'
        ],
        ClaimCategory.TEMPORAL: [
            'before', 'after', 'then', 'when', 'during', 'year', 'day',
            'time', 'past', 'future', 'present', 'first', 'last', 'begin', 'end'
        ],
        ClaimCategory.LOCATION: [
            'place', 'city', 'town', 'country', 'house', 'room', 'location',
            'where', 'here', 'there', 'travel', 'arrive', 'leave', 'home'
        ]
    }
    
    def __init__(
        self,
        index: VectorIndexBuilder,
        embedding_fn,  # Function to generate embeddings
        default_top_k: int = 10,
        min_similarity: float = 0.3
    ):
        """
        Initialize the retriever.
        
        Args:
            index: VectorIndexBuilder with indexed chunks
            embedding_fn: Function that takes text, returns embedding
            default_top_k: Default number of results
            min_similarity: Minimum similarity threshold
        """
        self.index = index
        self.embedding_fn = embedding_fn
        self.default_top_k = default_top_k
        self.min_similarity = min_similarity
    
    def categorize_claim(self, claim_text: str) -> ClaimCategory:
        """
        Determine the category of a claim based on keywords.
        
        Args:
            claim_text: The claim text
            
        Returns:
            Most relevant ClaimCategory
        """
        claim_lower = claim_text.lower()
        
        scores = {}
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in claim_lower)
            scores[category] = score
        
        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        
        return ClaimCategory.GENERAL
    
    def _get_retrieval_config(
        self,
        category: ClaimCategory
    ) -> Dict[str, Any]:
        """
        Get retrieval configuration based on claim category.
        
        Different categories need different retrieval strategies:
        - Violence claims → look for conflict chunks
        - Relationship claims → look for dialogue chunks
        - etc.
        
        Args:
            category: ClaimCategory
            
        Returns:
            Dict with retrieval parameters
        """
        configs = {
            ClaimCategory.VIOLENCE: {
                'require_conflict': True,
                'require_dialogue': None,
                'boost_factor': 1.5
            },
            ClaimCategory.RELATIONSHIP: {
                'require_conflict': None,
                'require_dialogue': True,
                'boost_factor': 1.3
            },
            ClaimCategory.AUTHORITY: {
                'require_conflict': None,
                'require_dialogue': None,
                'boost_factor': 1.2
            },
            ClaimCategory.FEAR: {
                'require_conflict': None,
                'require_dialogue': None,
                'boost_factor': 1.2
            },
            ClaimCategory.MOTIVATION: {
                'require_conflict': None,
                'require_dialogue': True,
                'boost_factor': 1.1
            },
            ClaimCategory.GENERAL: {
                'require_conflict': None,
                'require_dialogue': None,
                'boost_factor': 1.0
            }
        }
        
        return configs.get(category, configs[ClaimCategory.GENERAL])
    
    def retrieve_for_claim(
        self,
        claim_text: str,
        story_id: str,
        top_k: Optional[int] = None,
        category_override: Optional[ClaimCategory] = None
    ) -> List[RetrievedEvidence]:
        """
        Retrieve evidence for a specific claim.
        
        This is the main retrieval function. It:
        1. Categorizes the claim
        2. Generates query embedding
        3. Applies category-specific filters
        4. Retrieves and re-ranks results
        
        Args:
            claim_text: The claim to find evidence for
            story_id: Story to search in
            top_k: Number of results (default: self.default_top_k)
            category_override: Force a specific category
            
        Returns:
            List of RetrievedEvidence objects
        """
        top_k = top_k or self.default_top_k
        
        # Step 1: Categorize claim
        category = category_override or self.categorize_claim(claim_text)
        config = self._get_retrieval_config(category)
        
        logger.debug(f"Retrieving for claim category: {category.value}")
        
        # Step 2: Generate query embedding
        query_embedding = self.embedding_fn(claim_text)
        
        # Step 3: Search with filters
        # First, try with category-specific filters
        results = self.index.search(
            query_embedding=query_embedding,
            top_k=top_k,
            story_id=story_id,
            require_dialogue=config.get('require_dialogue'),
            require_conflict=config.get('require_conflict'),
            min_similarity=self.min_similarity
        )
        
        # If filtered search returns too few results, try without filters
        if len(results) < top_k // 2:
            logger.debug("Relaxing filters due to insufficient results")
            results = self.index.search(
                query_embedding=query_embedding,
                top_k=top_k,
                story_id=story_id,
                min_similarity=self.min_similarity
            )
        
        # Step 4: Convert and re-rank
        evidence_list = []
        boost = config.get('boost_factor', 1.0)
        
        for indexed_chunk, similarity in results:
            # Compute relevance score
            # Boost if chunk matches category expectations
            relevance = similarity
            
            if category == ClaimCategory.VIOLENCE and indexed_chunk.chunk.has_conflict:
                relevance *= boost
            elif category == ClaimCategory.RELATIONSHIP and indexed_chunk.chunk.has_dialogue:
                relevance *= boost
            
            evidence = RetrievedEvidence(
                chunk_id=indexed_chunk.chunk.chunk_id,
                story_id=indexed_chunk.chunk.story_id,
                chapter_id=indexed_chunk.chunk.chapter_id,
                chapter_title=indexed_chunk.chunk.chapter_title,
                content=indexed_chunk.chunk.content,
                similarity_score=similarity,
                relevance_score=relevance,
                word_count=indexed_chunk.chunk.word_count,
                has_dialogue=indexed_chunk.chunk.has_dialogue,
                has_conflict=indexed_chunk.chunk.has_conflict
            )
            evidence_list.append(evidence)
        
        # Sort by relevance score
        evidence_list.sort(key=lambda e: e.relevance_score, reverse=True)
        
        return evidence_list[:top_k]
    
    def retrieve_multi_claim(
        self,
        claims: List[Dict[str, Any]],
        story_id: str,
        top_k_per_claim: int = 5
    ) -> Dict[str, List[RetrievedEvidence]]:
        """
        Retrieve evidence for multiple claims efficiently.
        
        Args:
            claims: List of claim dicts with 'id' and 'text'
            story_id: Story to search in
            top_k_per_claim: Results per claim
            
        Returns:
            Dict mapping claim_id to evidence list
        """
        results = {}
        
        for claim in claims:
            claim_id = claim.get('id', str(hash(claim['text'])))
            claim_text = claim['text']
            
            evidence = self.retrieve_for_claim(
                claim_text=claim_text,
                story_id=story_id,
                top_k=top_k_per_claim
            )
            
            results[claim_id] = evidence
        
        return results
    
    def aggregate_evidence(
        self,
        all_evidence: Dict[str, List[RetrievedEvidence]],
        dedup: bool = True
    ) -> List[RetrievedEvidence]:
        """
        Aggregate evidence from multiple claims, optionally deduping.
        
        Args:
            all_evidence: Dict from retrieve_multi_claim
            dedup: Whether to remove duplicate chunks
            
        Returns:
            Combined, deduplicated evidence list
        """
        seen_chunks = set()
        aggregated = []
        
        for claim_id, evidence_list in all_evidence.items():
            for evidence in evidence_list:
                if dedup and evidence.chunk_id in seen_chunks:
                    continue
                
                seen_chunks.add(evidence.chunk_id)
                aggregated.append(evidence)
        
        # Sort by relevance
        aggregated.sort(key=lambda e: e.relevance_score, reverse=True)
        
        return aggregated
