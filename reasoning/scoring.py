"""
Consistency Scoring Module

This module aggregates all contradiction results and produces
the FINAL BINARY DECISION (0 or 1).

WHY FINAL DECISION IS NOT DELEGATED TO LLM:
1. LLM decisions are not reproducible
2. LLM can be swayed by prompt phrasing
3. Our approach: aggregate evidence, apply rules, decide
4. This is VERIFIABLE and EXPLAINABLE

SCORING PHILOSOPHY:
- One critical contradiction → likely inconsistent
- Multiple major contradictions → definitely inconsistent
- Minor contradictions alone → may be consistent
- No contradictions → consistent

The threshold is tunable based on validation data.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from loguru import logger

from .contradiction_checks import (
    ContradictionResult, 
    ContradictionType, 
    ContradictionSeverity
)


@dataclass
class FinalDecision:
    """Final consistency decision for a story."""
    story_id: str
    decision: int  # 1 = consistent, 0 = contradiction
    confidence: float  # 0-1, how confident in decision
    score: float  # Numerical score before thresholding
    
    # Detailed breakdown
    total_claims: int
    total_contradictions: int
    critical_count: int
    major_count: int
    minor_count: int
    
    # Explanation
    rationale: str
    key_contradictions: List[Dict[str, Any]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'story_id': self.story_id,
            'decision': self.decision,
            'confidence': self.confidence,
            'score': self.score,
            'total_claims': self.total_claims,
            'total_contradictions': self.total_contradictions,
            'critical_count': self.critical_count,
            'major_count': self.major_count,
            'minor_count': self.minor_count,
            'rationale': self.rationale,
            'key_contradictions': self.key_contradictions
        }


class ScoringStrategy(Enum):
    """Available scoring strategies."""
    WEIGHTED_SUM = "weighted_sum"       # Weight by severity
    CRITICAL_FIRST = "critical_first"   # Critical overrides all
    MAJORITY_VOTE = "majority_vote"     # Percentage-based
    CONFIDENCE_WEIGHTED = "confidence_weighted"  # Weight by confidence


class ConsistencyScorer:
    """
    Aggregates contradiction results and produces final decision.
    
    This is the FINAL DECISION MAKER. It:
    1. Collects all contradiction results
    2. Applies severity weighting
    3. Computes aggregate score
    4. Thresholds to binary decision
    5. Generates explanation
    
    The decision is DETERMINISTIC given the same inputs.
    """
    
    # Severity weights for scoring
    SEVERITY_WEIGHTS = {
        ContradictionSeverity.CRITICAL: 10.0,
        ContradictionSeverity.MAJOR: 5.0,
        ContradictionSeverity.MINOR: 1.0,
        ContradictionSeverity.NONE: 0.0
    }
    
    # Type weights (some contradiction types are more serious)
    TYPE_WEIGHTS = {
        ContradictionType.DIRECT: 1.5,    # Direct contradictions are serious
        ContradictionType.CAUSAL: 1.3,    # Causal issues are significant
        ContradictionType.TEMPORAL: 1.2,  # Timeline issues matter
        ContradictionType.CONSTRAINT: 1.1,
        ContradictionType.NONE: 0.0
    }
    
    def __init__(
        self,
        strategy: ScoringStrategy = ScoringStrategy.WEIGHTED_SUM,
        threshold: float = 0.3,  # Score threshold for inconsistency
        critical_override: bool = True,  # One critical = inconsistent
        min_confidence: float = 0.5  # Ignore low-confidence results
    ):
        """
        Initialize the scorer.
        
        Args:
            strategy: Scoring strategy to use
            threshold: Score threshold (above = inconsistent)
            critical_override: Whether critical contradictions auto-fail
            min_confidence: Minimum confidence to count a result
        """
        self.strategy = strategy
        self.threshold = threshold
        self.critical_override = critical_override
        self.min_confidence = min_confidence
    
    def _filter_by_confidence(
        self,
        results: List[ContradictionResult]
    ) -> List[ContradictionResult]:
        """Filter out low-confidence results."""
        return [r for r in results if r.confidence >= self.min_confidence]
    
    def _compute_weighted_score(
        self,
        results: List[ContradictionResult]
    ) -> Tuple[float, int, int, int]:
        """
        Compute weighted contradiction score.
        
        Returns:
            (score, critical_count, major_count, minor_count)
        """
        score = 0.0
        critical = 0
        major = 0
        minor = 0
        
        for result in results:
            if not result.is_contradiction:
                continue
            
            # Get weights
            severity_weight = self.SEVERITY_WEIGHTS.get(
                result.severity, 0.0
            )
            type_weight = self.TYPE_WEIGHTS.get(
                result.contradiction_type, 1.0
            )
            
            # Add to score
            contribution = severity_weight * type_weight * result.confidence
            score += contribution
            
            # Count by severity
            if result.severity == ContradictionSeverity.CRITICAL:
                critical += 1
            elif result.severity == ContradictionSeverity.MAJOR:
                major += 1
            elif result.severity == ContradictionSeverity.MINOR:
                minor += 1
        
        return score, critical, major, minor
    
    def _normalize_score(
        self,
        score: float,
        num_claims: int
    ) -> float:
        """
        Normalize score by number of claims.
        
        This ensures stories with more claims aren't penalized.
        """
        if num_claims == 0:
            return 0.0
        
        # Normalize to roughly 0-1 range
        # Max expected score per claim is ~15 (critical + direct)
        max_expected = num_claims * 15.0
        return min(score / max_expected, 1.0)
    
    def _generate_rationale(
        self,
        decision: int,
        score: float,
        critical: int,
        major: int,
        minor: int,
        total_claims: int
    ) -> str:
        """Generate human-readable rationale for decision."""
        if decision == 0:  # Contradiction
            reasons = []
            
            if critical > 0:
                reasons.append(f"{critical} critical contradiction(s)")
            if major > 0:
                reasons.append(f"{major} major contradiction(s)")
            if minor > 0:
                reasons.append(f"{minor} minor contradiction(s)")
            
            return f"Inconsistent: {', '.join(reasons)}. Score: {score:.2f}"
        else:
            if total_claims == 0:
                return "Consistent: No testable claims extracted"
            return f"Consistent: No significant contradictions found in {total_claims} claims"
    
    def _get_key_contradictions(
        self,
        results: List[ContradictionResult],
        max_items: int = 5
    ) -> List[Dict[str, Any]]:
        """Get the most important contradictions for explanation."""
        contradictions = [r for r in results if r.is_contradiction]
        
        # Sort by severity and confidence
        contradictions.sort(
            key=lambda r: (
                self.SEVERITY_WEIGHTS.get(r.severity, 0),
                r.confidence
            ),
            reverse=True
        )
        
        return [c.to_dict() for c in contradictions[:max_items]]
    
    def score_story(
        self,
        story_id: str,
        results: List[ContradictionResult]
    ) -> FinalDecision:
        """
        Score a single story and produce final decision.
        
        This is the MAIN entry point. It:
        1. Filters by confidence
        2. Computes weighted score
        3. Applies threshold logic
        4. Generates explanation
        
        Args:
            story_id: Unique story identifier
            results: All ContradictionResults for this story
            
        Returns:
            FinalDecision with binary output and explanation
        """
        logger.info(f"Scoring story: {story_id}")
        
        # Filter results
        filtered = self._filter_by_confidence(results)
        
        # Compute score
        score, critical, major, minor = self._compute_weighted_score(filtered)
        total_contradictions = critical + major + minor
        
        # Normalize
        normalized_score = self._normalize_score(score, len(filtered))
        
        # Decision logic
        if self.critical_override and critical > 0:
            # Critical contradictions auto-fail
            decision = 0
            confidence = min(0.9, 0.7 + critical * 0.1)
        elif normalized_score > self.threshold:
            # Score exceeds threshold
            decision = 0
            confidence = min(0.95, 0.6 + normalized_score * 0.3)
        else:
            # Consistent
            decision = 1
            confidence = min(0.95, 0.6 + (1 - normalized_score) * 0.3)
        
        # Generate explanation
        rationale = self._generate_rationale(
            decision, normalized_score, critical, major, minor, len(filtered)
        )
        
        key_contradictions = self._get_key_contradictions(results)
        
        return FinalDecision(
            story_id=story_id,
            decision=decision,
            confidence=confidence,
            score=normalized_score,
            total_claims=len(results),
            total_contradictions=total_contradictions,
            critical_count=critical,
            major_count=major,
            minor_count=minor,
            rationale=rationale,
            key_contradictions=key_contradictions
        )
    
    def score_all(
        self,
        all_results: Dict[str, List[ContradictionResult]]
    ) -> Dict[str, FinalDecision]:
        """
        Score all stories.
        
        Args:
            all_results: Dict mapping story_id to results list
            
        Returns:
            Dict mapping story_id to FinalDecision
        """
        decisions = {}
        
        for story_id, results in all_results.items():
            decisions[story_id] = self.score_story(story_id, results)
        
        return decisions
    
    def to_submission_format(
        self,
        decisions: Dict[str, FinalDecision]
    ) -> List[Dict[str, Any]]:
        """
        Convert decisions to submission format.
        
        Args:
            decisions: Dict of FinalDecisions
            
        Returns:
            List ready for CSV export
        """
        rows = []
        
        for story_id, decision in sorted(decisions.items()):
            rows.append({
                'story_id': story_id,
                'prediction': decision.decision
            })
        
        return rows
    
    def calibrate_threshold(
        self,
        validation_results: Dict[str, List[ContradictionResult]],
        ground_truth: Dict[str, int]
    ) -> float:
        """
        Find optimal threshold using validation data.
        
        This is for tuning if validation data is available.
        
        Args:
            validation_results: Results on validation set
            ground_truth: True labels {story_id: 0|1}
            
        Returns:
            Optimal threshold value
        """
        best_threshold = self.threshold
        best_accuracy = 0.0
        
        for candidate in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            self.threshold = candidate
            decisions = self.score_all(validation_results)
            
            correct = sum(
                1 for sid, d in decisions.items()
                if ground_truth.get(sid) == d.decision
            )
            accuracy = correct / max(len(decisions), 1)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = candidate
        
        self.threshold = best_threshold
        logger.info(f"Calibrated threshold to {best_threshold} (accuracy: {best_accuracy:.2%})")
        
        return best_threshold
