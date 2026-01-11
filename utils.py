"""
Utility functions for the Track A pipeline.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    
    if config_file.exists():
        with open(config_file) as f:
            return json.load(f)
    
    # Return defaults
    return {
        "pipeline": {
            "chunking": {
                "target_words": 750,
                "min_words": 400,
                "max_words": 1000,
                "overlap_words": 50,
                "strategy": "semantic"
            },
            "retrieval": {
                "top_k": 10,
                "min_similarity": 0.3
            },
            "scoring": {
                "threshold": 0.3,
                "critical_override": True,
                "min_confidence": 0.5
            }
        }
    }


def validate_directories(
    novels_dir: str,
    backstories_dir: str,
    create: bool = True
) -> bool:
    """
    Validate that required directories exist.
    
    Args:
        novels_dir: Path to novels directory
        backstories_dir: Path to backstories directory
        create: Create directories if missing
        
    Returns:
        True if valid
    """
    novels_path = Path(novels_dir)
    backstories_path = Path(backstories_dir)
    
    if create:
        novels_path.mkdir(parents=True, exist_ok=True)
        backstories_path.mkdir(parents=True, exist_ok=True)
    
    if not novels_path.exists():
        logger.error(f"Novels directory not found: {novels_dir}")
        return False
    
    if not backstories_path.exists():
        logger.error(f"Backstories directory not found: {backstories_dir}")
        return False
    
    # Check for content
    novels = list(novels_path.glob("*.txt"))
    if not novels:
        logger.warning(f"No .txt files in novels directory: {novels_dir}")
    
    return True


def count_words(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def truncate_text(text: str, max_chars: int = 500, suffix: str = "...") -> str:
    """Truncate text to max characters."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


def format_evidence(evidence_list, max_items: int = 3) -> str:
    """Format evidence list for display."""
    lines = []
    for i, e in enumerate(evidence_list[:max_items]):
        lines.append(f"  [{i+1}] Chapter {e.chapter_id}: {truncate_text(e.content, 200)}")
    
    if len(evidence_list) > max_items:
        lines.append(f"  ... and {len(evidence_list) - max_items} more")
    
    return "\n".join(lines)


def print_summary(results: Dict[str, Any]):
    """Print results summary to console."""
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    total = len(results)
    consistent = sum(1 for r in results.values() if r.decision == 1)
    contradictions = total - consistent
    
    print(f"\nTotal stories:    {total}")
    print(f"Consistent (1):   {consistent}")
    print(f"Contradictions (0): {contradictions}")
    
    print("\nPer-story breakdown:")
    for story_id, result in sorted(results.items()):
        label = "✓ CONSISTENT" if result.decision == 1 else "✗ CONTRADICTION"
        print(f"  {story_id}: {label} (score={result.score:.2f}, conf={result.confidence:.2f})")
    
    print("=" * 60)
