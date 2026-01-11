"""
Claim Extraction Module

This module converts backstories into explicit, testable claims.

WHY CLAIM EXTRACTION IS ESSENTIAL:
1. Backstories are vague: "He had a rough childhood"
2. Claims are testable: "He distrusts authority figures"
3. Each claim can be independently verified against the novel
4. This enables EVIDENCE-BASED reasoning, not vibes

CLAIM TYPES:
- Beliefs: What the character thinks is true
- Fears: What the character is afraid of
- Motivations: What drives the character
- Constraints: What limits the character
- Assumptions: What the backstory assumes about the world

QUALITY REQUIREMENTS:
- Each claim must be ATOMIC (one idea)
- Each claim must be TESTABLE (can be verified)
- Each claim must be EXPLICIT (no ambiguity)
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import re
from loguru import logger


class ClaimType(Enum):
    """Types of claims that can be extracted from backstories."""
    BELIEF = "belief"           # What character believes
    FEAR = "fear"               # What character fears
    MOTIVATION = "motivation"   # What drives character
    CONSTRAINT = "constraint"   # What limits character
    RELATIONSHIP = "relationship"  # Character relationships
    TRAIT = "trait"             # Character traits/attributes
    EVENT = "event"             # Events that happened
    KNOWLEDGE = "knowledge"     # What character knows
    ASSUMPTION = "assumption"   # World assumptions


@dataclass
class ExtractedClaim:
    """A single extracted claim from a backstory."""
    claim_id: str
    claim_type: ClaimType
    text: str
    original_context: str  # Part of backstory this came from
    confidence: float      # How confident we are in extraction
    testable: bool        # Whether this can be tested
    keywords: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'claim_id': self.claim_id,
            'claim_type': self.claim_type.value,
            'text': self.text,
            'original_context': self.original_context,
            'confidence': self.confidence,
            'testable': self.testable,
            'keywords': self.keywords
        }


# Structured prompt for claim extraction
CLAIM_EXTRACTION_PROMPT = '''You are an expert at analyzing character backstories and extracting explicit, testable claims.

Given a backstory, extract ALL claims that can be verified against a novel. Each claim must be:
1. ATOMIC - Contains exactly one idea
2. TESTABLE - Can be verified or contradicted by evidence
3. EXPLICIT - No ambiguity or vague language

BAD claims (too vague):
- "He had a rough childhood"
- "She is complicated"
- "They went through a lot"

GOOD claims (explicit and testable):
- "He distrusts authority figures"
- "She fears abandonment by loved ones"
- "They witnessed their parents' death"
- "He cannot read or write"
- "She believes revenge is justified"

For each claim, provide:
- type: one of [belief, fear, motivation, constraint, relationship, trait, event, knowledge, assumption]
- text: the explicit claim
- keywords: 2-5 keywords for searching

BACKSTORY:
{backstory}

Respond in JSON format:
{{
    "claims": [
        {{
            "type": "belief|fear|motivation|constraint|relationship|trait|event|knowledge|assumption",
            "text": "explicit claim statement",
            "keywords": ["keyword1", "keyword2"],
            "original_context": "relevant part of backstory"
        }}
    ]
}}

Extract as many claims as possible. Be thorough.'''


class ClaimExtractor:
    """
    Extracts explicit, testable claims from backstories.
    
    This is a CRITICAL component because:
    1. It converts vague backstories into testable statements
    2. Each claim can be independently verified
    3. This enables systematic contradiction checking
    
    Uses LLM for extraction but with STRUCTURED output.
    The LLM is a tool here, not the decision maker.
    """
    
    def __init__(self, llm_interface):
        """
        Initialize the claim extractor.
        
        Args:
            llm_interface: LLM interface for claim extraction
        """
        self.llm = llm_interface
        self._claim_counter = 0
    
    def _generate_claim_id(self, story_id: str) -> str:
        """Generate unique claim ID."""
        self._claim_counter += 1
        return f"{story_id}_claim_{self._claim_counter:03d}"
    
    def _parse_llm_response(
        self,
        response: str,
        story_id: str,
        backstory: str
    ) -> List[ExtractedClaim]:
        """
        Parse LLM response into ExtractedClaim objects.
        
        Handles:
        - JSON extraction from response
        - Validation of claim structure
        - Fallback for malformed responses
        """
        claims = []
        
        # Try to extract JSON from response
        try:
            # Find JSON in response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
            else:
                logger.warning("No JSON found in LLM response")
                return self._fallback_extraction(backstory, story_id)
            
            raw_claims = data.get('claims', [])
            
            for raw in raw_claims:
                claim_type_str = raw.get('type', 'assumption')
                try:
                    claim_type = ClaimType(claim_type_str)
                except ValueError:
                    claim_type = ClaimType.ASSUMPTION
                
                claim = ExtractedClaim(
                    claim_id=self._generate_claim_id(story_id),
                    claim_type=claim_type,
                    text=raw.get('text', ''),
                    original_context=raw.get('original_context', '')[:500],
                    confidence=0.8,  # Default confidence for LLM extraction
                    testable=True,
                    keywords=raw.get('keywords', [])
                )
                
                # Validate claim
                if self._is_valid_claim(claim):
                    claims.append(claim)
                else:
                    logger.debug(f"Rejected invalid claim: {claim.text[:50]}")
        
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            return self._fallback_extraction(backstory, story_id)
        
        return claims
    
    def _is_valid_claim(self, claim: ExtractedClaim) -> bool:
        """
        Validate that a claim meets quality requirements.
        
        Requirements:
        - Non-empty text
        - Minimum length (not too short)
        - Not too vague (contains concrete words)
        """
        if not claim.text or len(claim.text) < 10:
            return False
        
        # Check for vague words
        vague_words = ['stuff', 'things', 'lot', 'very', 'somewhat', 'kind of']
        text_lower = claim.text.lower()
        vague_count = sum(1 for w in vague_words if w in text_lower)
        
        if vague_count > 1:
            return False
        
        return True
    
    def _fallback_extraction(
        self,
        backstory: str,
        story_id: str
    ) -> List[ExtractedClaim]:
        """
        Rule-based fallback when LLM extraction fails.
        
        Uses pattern matching to extract basic claims.
        Less thorough but more reliable.
        """
        claims = []
        sentences = re.split(r'[.!?]+', backstory)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            
            # Detect claim type by keywords
            claim_type = ClaimType.ASSUMPTION
            text_lower = sentence.lower()
            
            if any(w in text_lower for w in ['believe', 'think', 'feel']):
                claim_type = ClaimType.BELIEF
            elif any(w in text_lower for w in ['fear', 'afraid', 'scared']):
                claim_type = ClaimType.FEAR
            elif any(w in text_lower for w in ['want', 'desire', 'seek', 'goal']):
                claim_type = ClaimType.MOTIVATION
            elif any(w in text_lower for w in ['cannot', 'unable', 'forbidden']):
                claim_type = ClaimType.CONSTRAINT
            elif any(w in text_lower for w in ['friend', 'enemy', 'love', 'hate']):
                claim_type = ClaimType.RELATIONSHIP
            
            # Extract keywords
            words = re.findall(r'\b[a-z]{4,}\b', text_lower)
            keywords = list(set(words))[:5]
            
            claim = ExtractedClaim(
                claim_id=self._generate_claim_id(story_id),
                claim_type=claim_type,
                text=sentence,
                original_context=sentence,
                confidence=0.5,  # Lower confidence for fallback
                testable=True,
                keywords=keywords
            )
            
            claims.append(claim)
        
        return claims
    
    def extract_claims(
        self,
        backstory: str,
        story_id: str
    ) -> List[ExtractedClaim]:
        """
        Extract claims from a backstory.
        
        This is the main entry point. It:
        1. Sends backstory to LLM with structured prompt
        2. Parses response into claims
        3. Validates and filters claims
        4. Falls back to rules if LLM fails
        
        Args:
            backstory: The hypothetical backstory text
            story_id: Unique story identifier
            
        Returns:
            List of ExtractedClaim objects
        """
        logger.info(f"Extracting claims from backstory for {story_id}")
        
        # Reset counter for this story
        self._claim_counter = 0
        
        # Prepare prompt
        prompt = CLAIM_EXTRACTION_PROMPT.format(backstory=backstory)
        
        # Get LLM response
        try:
            response = self.llm.generate(
                prompt=prompt,
                max_tokens=2000,
                temperature=0.3  # Low temperature for consistency
            )
            
            claims = self._parse_llm_response(response, story_id, backstory)
            
            if not claims:
                logger.warning("LLM extraction returned no claims, using fallback")
                claims = self._fallback_extraction(backstory, story_id)
        
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            claims = self._fallback_extraction(backstory, story_id)
        
        logger.info(f"Extracted {len(claims)} claims for {story_id}")
        return claims
    
    def extract_claims_batch(
        self,
        backstories: Dict[str, str]
    ) -> Dict[str, List[ExtractedClaim]]:
        """
        Extract claims from multiple backstories.
        
        Args:
            backstories: Dict mapping story_id to backstory text
            
        Returns:
            Dict mapping story_id to list of claims
        """
        results = {}
        
        for story_id, backstory in backstories.items():
            results[story_id] = self.extract_claims(backstory, story_id)
        
        return results
    
    def claims_to_queries(
        self,
        claims: List[ExtractedClaim]
    ) -> List[Dict[str, Any]]:
        """
        Convert claims to retrieval queries.
        
        Each claim becomes a query for evidence retrieval.
        Keywords are used to enhance the query.
        
        Args:
            claims: List of ExtractedClaim objects
            
        Returns:
            List of query dicts with 'id', 'text', 'keywords'
        """
        queries = []
        
        for claim in claims:
            # Combine claim text with keywords for richer query
            query_text = claim.text
            if claim.keywords:
                query_text += " " + " ".join(claim.keywords)
            
            queries.append({
                'id': claim.claim_id,
                'text': query_text,
                'original_claim': claim.text,
                'claim_type': claim.claim_type.value,
                'keywords': claim.keywords
            })
        
        return queries
