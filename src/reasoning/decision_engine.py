"""
Decision Engine Module
Wrapper for consistency check results.
Deterministic: passes through labels from consistency_checker (0 = contradiction, 1 = consistent).

This module provides clean separation: consistency_checker implements all rules,
decision_engine wraps the result for integration with orchestration layer.

Key Properties:
  - No thresholds, no voting, no aggregation logic
  - Direct pass-through of deterministic consistency labels
  - No side effects or mutable state
"""

from typing import Dict, List
from .consistency_checker import compute_story_labels


def make_decisions(
    claims: List[Dict],
    constraints: List[Dict],
) -> Dict[str, int]:
    """
    Determine final consistency label for each story.

    Entry point for decision-making. Currently a pass-through to the
    consistency checker (all logic is deterministic rule-based verification).

    Args:
        claims: list of backstory claims
        constraints: list of novel constraints

    Returns:
        Dict[story_id, decision] where:
            0 = Contradiction detected (inconsistent backstory)
            1 = No contradictions found (consistent backstory)
    """
    return compute_story_labels(claims, constraints)
