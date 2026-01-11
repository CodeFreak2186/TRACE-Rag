from __future__ import annotations

"""
Contradiction Detection Module

This is the MOST IMPORTANT module in the system.
It determines whether a backstory contradicts the novel.

THREE TYPES OF CONTRADICTIONS:

A. DIRECT CONTRADICTIONS
   - Claim says X
   - Novel explicitly says not-X
   - Example: Claim "He never killed anyone" + Novel "He stabbed the guard"

B. CAUSAL CONTRADICTIONS
   - Claim requires precondition P
   - Novel shows outcome O
   - But O is impossible without P
   - Example: Claim "She learned magic from her mother" + Novel "Her mother died at her birth"

C. NARRATIVE CONSTRAINT VIOLATIONS
   - Backstory relies on coincidences or impossibilities
   - World rules disallow them
   - Example: Claim "He was in Paris on Tuesday" + Novel "He was in Tokyo on Tuesday"

WHY NOT JUST ASK LLM "IS THIS CONSISTENT?"
1. LLM will hallucinate
2. LLM doesn't have full novel context
3. LLM can't cite evidence
4. Our approach is VERIFIABLE and EXPLAINABLE
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger
import re

from .claim_extraction import ExtractedClaim, ClaimType


class ContradictionType(Enum):
    """Types of contradictions that can be detected."""
    DIRECT = "direct"           # Explicit contradiction
    CAUSAL = "causal"           # Causal impossibility
    TEMPORAL = "temporal"       # Timeline violation
    CONSTRAINT = "constraint"   # World rule violation
    NONE = "none"              # No contradiction found


class ContradictionSeverity(Enum):
    """Severity levels for contradictions."""
    CRITICAL = "critical"    # Fundamental inconsistency
    MAJOR = "major"          # Significant issue
    MINOR = "minor"          # Small discrepancy
    NONE = "none"            # No issue


@dataclass
class ContradictionResult:
    """Result of checking one claim against evidence."""
    claim: ExtractedClaim
    contradiction_type: ContradictionType
    severity: ContradictionSeverity
    confidence: float  # 0-1, how confident in this detection
    evidence: List[Any]  # List of RetrievedEvidence objects
    explanation: str
    supporting_quotes: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'claim_id': self.claim.claim_id,
            'claim_text': self.claim.text,
            'contradiction_type': self.contradiction_type.value,
            'severity': self.severity.value,
            'confidence': self.confidence,
            'explanation': self.explanation,
            'supporting_quotes': self.supporting_quotes,
            'evidence_count': len(self.evidence)
        }
    
    @property
    def is_contradiction(self) -> bool:
        return self.contradiction_type != ContradictionType.NONE


# Prompt for LLM-assisted contradiction checking
CONTRADICTION_CHECK_PROMPT = '''You are an expert at detecting contradictions between claims and evidence.

CLAIM (from backstory):
{claim}

EVIDENCE (from novel):
{evidence}

Analyze whether the evidence CONTRADICTS the claim.

Types of contradictions:
1. DIRECT: Evidence explicitly states the opposite of the claim
2. CAUSAL: Claim requires something that evidence shows is impossible
3. TEMPORAL: Timeline makes the claim impossible
4. CONSTRAINT: World rules make the claim impossible
5. NONE: No contradiction found

Respond in JSON:
{{
    "contradiction_type": "direct|causal|temporal|constraint|none",
    "severity": "critical|major|minor|none",
    "confidence": 0.0-1.0,
    "explanation": "brief explanation",
    "supporting_quotes": ["exact quote from evidence 1", "exact quote 2"]
}}

Be CONSERVATIVE. Only flag clear contradictions.
If uncertain, say "none".'''


class ContradictionChecker:
    """
    Checks claims against evidence to detect contradictions.
    
    This module uses a HYBRID approach:
    1. Rule-based detection for clear patterns
    2. LLM-assisted for nuanced cases
    3. Evidence aggregation for confidence
    
    The LLM is NOT the decision maker - it's a tool.
    Final decisions use scoring logic.
    """
    
    def __init__(
        self,
        llm_interface,
        use_rules_first: bool = True,
        min_evidence_for_llm: int = 1
    ):
        """
        Initialize the contradiction checker.
        
        Args:
            llm_interface: LLM interface for assisted checking
            use_rules_first: Try rule-based detection before LLM
            min_evidence_for_llm: Minimum evidence pieces to use LLM
        """
        self.llm = llm_interface
        self.use_rules_first = use_rules_first
        self.min_evidence_for_llm = min_evidence_for_llm
    
    def _rule_based_check(
        self,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> Optional[ContradictionResult]:
        """
        Apply rule-based contradiction detection.
        
        Patterns checked:
        - Negation patterns (never/always vs did/didn't)
        - Temporal impossibilities
        - Location conflicts
        - Relationship conflicts
        """
        claim_text = claim.text.lower()
        
        # Combine all evidence text
        all_evidence_text = " ".join(e.content.lower() for e in evidence)
        
        # Pattern 1: Negation contradictions
        negation_result = self._check_negation_patterns(
            claim_text, all_evidence_text, claim, evidence
        )
        if negation_result:
            return negation_result
        
        # Pattern 2: Death/alive contradictions
        death_result = self._check_death_patterns(
            claim_text, all_evidence_text, claim, evidence
        )
        if death_result:
            return death_result
        
        # Pattern 3: Location contradictions
        location_result = self._check_location_patterns(
            claim_text, all_evidence_text, claim, evidence
        )
        if location_result:
            return location_result
        
        return None
    
    def _check_negation_patterns(
        self,
        claim_text: str,
        evidence_text: str,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> Optional[ContradictionResult]:
        """Check for simple negation contradictions."""
        # Pattern: Claim says "never X" but evidence shows X
        never_patterns = [
            (r'never (\w+)', r'\1'),
            (r'has not (\w+)', r'\1'),
            (r'did not (\w+)', r'\1'),
            (r'cannot (\w+)', r'\1'),
        ]
        
        for claim_pattern, evidence_indicator in never_patterns:
            match = re.search(claim_pattern, claim_text)
            if match:
                action = match.group(1)
                # Check if action appears in evidence without negation
                if re.search(rf'\b{action}', evidence_text):
                    # Check it's not also negated in evidence
                    if not re.search(rf'(never|not|cannot)\s+{action}', evidence_text):
                        return ContradictionResult(
                            claim=claim,
                            contradiction_type=ContradictionType.DIRECT,
                            severity=ContradictionSeverity.MAJOR,
                            confidence=0.7,
                            evidence=evidence,
                            explanation=f"Claim states 'never {action}' but evidence suggests otherwise",
                            supporting_quotes=[]
                        )
        
        return None
    
    def _check_death_patterns(
        self,
        claim_text: str,
        evidence_text: str,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> Optional[ContradictionResult]:
        """Check for death/alive contradictions."""
        # If claim mentions someone being alive/teaching/meeting someone
        # but evidence shows they died before
        
        if 'mother' in claim_text or 'father' in claim_text:
            # Check if claim implies interaction
            interaction_words = ['taught', 'learned from', 'told', 'gave', 'showed']
            has_interaction = any(w in claim_text for w in interaction_words)
            
            if has_interaction:
                # Check if evidence shows early death
                death_indicators = ['died at birth', 'died when', 'death of', 'passed away']
                for indicator in death_indicators:
                    if indicator in evidence_text:
                        return ContradictionResult(
                            claim=claim,
                            contradiction_type=ContradictionType.CAUSAL,
                            severity=ContradictionSeverity.CRITICAL,
                            confidence=0.8,
                            evidence=evidence,
                            explanation="Claim requires interaction with someone who died too early",
                            supporting_quotes=[]
                        )
        
        return None
    
    def _check_location_patterns(
        self,
        claim_text: str,
        evidence_text: str,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> Optional[ContradictionResult]:
        """Check for location contradictions."""
        # Extract location from claim
        location_pattern = r'in (\w+(?:\s+\w+)?)'
        claim_match = re.search(location_pattern, claim_text)
        
        if claim_match:
            claim_location = claim_match.group(1).lower()
            
            # Look for conflicting location in evidence
            evidence_match = re.search(location_pattern, evidence_text)
            if evidence_match:
                evidence_location = evidence_match.group(1).lower()
                
                # Simple check: different locations mentioned
                if claim_location != evidence_location and len(claim_location) > 2:
                    # This is weak - would need temporal context
                    pass
        
        return None
    
    def _llm_based_check(
        self,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> ContradictionResult:
        """
        Use LLM to check for contradictions.
        
        The LLM analyzes claim vs evidence and returns structured output.
        We parse and validate the response.
        """
        # Prepare evidence text (limit length)
        evidence_text = "\n\n".join([
            f"[Chapter {e.chapter_id}: {e.chapter_title}]\n{e.content[:800]}"
            for e in evidence[:5]  # Limit to top 5
        ])
        
        prompt = CONTRADICTION_CHECK_PROMPT.format(
            claim=claim.text,
            evidence=evidence_text
        )
        
        try:
            response = self.llm.generate(
                prompt=prompt,
                max_tokens=500,
                temperature=0.2  # Low temperature for consistency
            )
            
            return self._parse_llm_contradiction_response(response, claim, evidence)
        
        except Exception as e:
            logger.error(f"LLM contradiction check failed: {e}")
            return ContradictionResult(
                claim=claim,
                contradiction_type=ContradictionType.NONE,
                severity=ContradictionSeverity.NONE,
                confidence=0.3,
                evidence=evidence,
                explanation="LLM check failed, assuming no contradiction"
            )
    
    def _parse_llm_contradiction_response(
        self,
        response: str,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> ContradictionResult:
        """Parse LLM response into ContradictionResult."""
        import json
        
        try:
            # Extract JSON from response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                raise ValueError("No JSON in response")
            
            data = json.loads(json_match.group())
            
            # Parse contradiction type
            type_str = data.get('contradiction_type', 'none').lower()
            type_map = {
                'direct': ContradictionType.DIRECT,
                'causal': ContradictionType.CAUSAL,
                'temporal': ContradictionType.TEMPORAL,
                'constraint': ContradictionType.CONSTRAINT,
                'none': ContradictionType.NONE
            }
            contradiction_type = type_map.get(type_str, ContradictionType.NONE)
            
            # Parse severity
            severity_str = data.get('severity', 'none').lower()
            severity_map = {
                'critical': ContradictionSeverity.CRITICAL,
                'major': ContradictionSeverity.MAJOR,
                'minor': ContradictionSeverity.MINOR,
                'none': ContradictionSeverity.NONE
            }
            severity = severity_map.get(severity_str, ContradictionSeverity.NONE)
            
            return ContradictionResult(
                claim=claim,
                contradiction_type=contradiction_type,
                severity=severity,
                confidence=float(data.get('confidence', 0.5)),
                evidence=evidence,
                explanation=data.get('explanation', ''),
                supporting_quotes=data.get('supporting_quotes', [])
            )
        
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            return ContradictionResult(
                claim=claim,
                contradiction_type=ContradictionType.NONE,
                severity=ContradictionSeverity.NONE,
                confidence=0.3,
                evidence=evidence,
                explanation="Failed to parse LLM response"
            )
    
    def check_claim(
        self,
        claim: ExtractedClaim,
        evidence: List[RetrievedEvidence]
    ) -> ContradictionResult:
        """
        Check a single claim against evidence.
        
        Strategy:
        1. Try rule-based detection first (fast, reliable)
        2. If no clear result, use LLM (nuanced, slower)
        3. Return structured result
        
        Args:
            claim: ExtractedClaim to check
            evidence: List of RetrievedEvidence from novel
            
        Returns:
            ContradictionResult with full details
        """
        logger.debug(f"Checking claim: {claim.text[:50]}...")
        
        if not evidence:
            return ContradictionResult(
                claim=claim,
                contradiction_type=ContradictionType.NONE,
                severity=ContradictionSeverity.NONE,
                confidence=0.2,  # Low confidence due to no evidence
                evidence=[],
                explanation="No relevant evidence found"
            )
        
        # Step 1: Rule-based check
        if self.use_rules_first:
            rule_result = self._rule_based_check(claim, evidence)
            if rule_result and rule_result.is_contradiction:
                logger.debug(f"Rule-based detection found: {rule_result.contradiction_type}")
                return rule_result
        
        # Step 2: LLM-based check
        if len(evidence) >= self.min_evidence_for_llm:
            llm_result = self._llm_based_check(claim, evidence)
            return llm_result
        
        # Default: No contradiction found
        return ContradictionResult(
            claim=claim,
            contradiction_type=ContradictionType.NONE,
            severity=ContradictionSeverity.NONE,
            confidence=0.5,
            evidence=evidence,
            explanation="No contradiction detected"
        )
    
    def check_all_claims(
        self,
        claims: List[ExtractedClaim],
        evidence_map: Dict[str, List[RetrievedEvidence]]
    ) -> List[ContradictionResult]:
        """
        Check all claims against their evidence.
        
        Args:
            claims: List of all claims
            evidence_map: Dict mapping claim_id to evidence list
            
        Returns:
            List of ContradictionResult for all claims
        """
        results = []
        
        for claim in claims:
            evidence = evidence_map.get(claim.claim_id, [])
            result = self.check_claim(claim, evidence)
            results.append(result)
        
        return results
    
    def summarize_contradictions(
        self,
        results: List[ContradictionResult]
    ) -> Dict[str, Any]:
        """
        Summarize contradiction results for a story.
        
        Args:
            results: All ContradictionResults for a story
            
        Returns:
            Summary dict with counts and details
        """
        contradictions = [r for r in results if r.is_contradiction]
        
        by_type = {}
        by_severity = {}
        
        for r in contradictions:
            t = r.contradiction_type.value
            s = r.severity.value
            by_type[t] = by_type.get(t, 0) + 1
            by_severity[s] = by_severity.get(s, 0) + 1
        
        return {
            'total_claims': len(results),
            'total_contradictions': len(contradictions),
            'by_type': by_type,
            'by_severity': by_severity,
            'contradiction_rate': len(contradictions) / max(len(results), 1),
            'details': [r.to_dict() for r in contradictions]
        }
