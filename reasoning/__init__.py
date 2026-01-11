"""
Reasoning Module

This module handles all reasoning operations:
- Claim extraction from backstories
- Contradiction detection
- Scoring and aggregation

WHY REASONING IS SEPARATE FROM PATHWAY:
- Pathway is for DATA (ingestion, storage, retrieval)
- Reasoning is for LOGIC (analysis, decisions)
- This separation ensures:
  1. Clear architecture
  2. Testable components
  3. LLM is used judiciously, not blindly
"""

from .claim_extraction import ClaimExtractor, ExtractedClaim
from .contradiction_checks import ContradictionChecker, ContradictionResult
from .scoring import ConsistencyScorer, FinalDecision

__all__ = [
    'ClaimExtractor',
    'ExtractedClaim',
    'ContradictionChecker',
    'ContradictionResult',
    'ConsistencyScorer',
    'FinalDecision'
]
