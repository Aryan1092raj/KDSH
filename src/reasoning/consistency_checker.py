"""
Consistency Checker Module
Pure deterministic verifier of claim-constraint contradictions.

This module implements rule-based contradiction detection between backstory
claims and novel constraints. All logic is deterministic, fail-fast, and
requires explicit evidence for contradictions (no silent passes).

Key Properties:
  - No LLMs, no ML, no randomness
  - Early-exit on first contradiction per story
  - Explicit rule ordering: R0 → R1 → R2 → R4 → R5
  - All paths return explicit pass/fail (no implicit True)
  - No heuristics or learned thresholds
"""

from typing import List, Dict, Optional


def compute_story_labels(
    claims: List[Dict],
    constraints: List[Dict],
) -> Dict[str, int]:
    """
    Compute binary consistency labels per story_id.

    Deterministic verification: returns 0 (contradiction found) or 1 (no contradictions).
    Early-exits as soon as one contradiction is detected per story.

    Args:
        claims: list of backstory claim dicts with fields:
            {
                "story_id": str,
                "subject": str,
                "claim_type": "event" | "capability" | "belief" | "assumption",
                "predicate": str,
                "object": Optional[str],
                "time_scope": str,
                ...
            }
        constraints: list of novel constraint dicts with fields:
            {
                "story_id": str,
                "subject": str,
                "constraint_type": "event" | "causal" | "state" | "capability",
                "predicate": str,
                "object": Optional[str],
                "time_scope": str,
                ...
            }

    Returns:
        Dict[story_id, label] where:
            0 = at least one contradiction found (fail)
            1 = no contradictions found (pass)
    """
    claims_by_story = _group_by_story(claims)
    constraints_by_story = _group_by_story(constraints)

    story_ids = set(claims_by_story.keys()) | set(constraints_by_story.keys())
    labels: Dict[str, int] = {}

    for story_id in story_ids:
        story_claims = claims_by_story.get(story_id, [])
        story_constraints = constraints_by_story.get(story_id, [])

        # Fail immediately if any contradiction exists (R7.1)
        has_contradiction = _story_has_contradiction(
            story_claims,
            story_constraints,
        )
        labels[story_id] = 0 if has_contradiction else 1

    return labels


# ============================================================================
# INTERNAL: Grouping and Main Dispatcher
# ============================================================================


def _group_by_story(items: List[Dict]) -> Dict[str, List[Dict]]:
    """Group claim/constraint dicts by story_id."""
    by_story: Dict[str, List[Dict]] = {}
    for item in items:
        story_id = item.get("story_id")
        if story_id is None:
            continue
        by_story.setdefault(story_id, []).append(item)
    return by_story


def _story_has_contradiction(
    claims: List[Dict],
    constraints: List[Dict],
) -> bool:
    """
    Scan all (claim, constraint) pairs for a story. Return True immediately
    on first contradiction (early-exit, R7.1). Return False only if all pairs pass.

    Eligibility filters before calling _pair_contradiction():
      R0.1: Subject alignment (claim.subject == constraint.subject)
      R0.2: Type compatibility (claim_type compatible with constraint_type)
    """
    # Pre-index constraints by subject for O(1) lookup (R0.1)
    constraints_by_subject: Dict[str, List[Dict]] = {}
    for k in constraints:
        subj = (k.get("subject") or "").strip()
        if not subj:
            continue
        constraints_by_subject.setdefault(subj, []).append(k)

    for c in claims:
        claim_subject = (c.get("subject") or "").strip()
        if not claim_subject:
            # Claim with no subject: cannot compare (R0.1 skip)
            continue

        # R0.1: Filter constraints matching this subject
        subject_constraints = constraints_by_subject.get(claim_subject, [])
        if not subject_constraints:
            continue

        claim_type = (c.get("claim_type") or "").strip().lower()
        eligible_constraint_types = _CLAIM_CONSTRAINT_COMPAT.get(claim_type, [])

        for k in subject_constraints:
            k_type = (k.get("constraint_type") or "").strip().lower()

            # R0.2: Type compatibility filter
            if k_type not in eligible_constraint_types:
                continue

            # R7.1: Early-exit on first contradiction
            if _pair_contradiction(c, k):
                return True

    # R7.2: Explicit clean pass (no contradictions found)
    return False


# ============================================================================
# RULE R0: Compatibility Matrix
# ============================================================================

# Type compatibility matrix (R0.2): which constraint types can contradict which claim types
_CLAIM_CONSTRAINT_COMPAT: Dict[str, List[str]] = {
    "event": ["event", "causal"],
    "capability": ["capability"],
    "belief": ["event", "capability"],  # indirect only (not directly contradicted)
    "assumption": ["event"],
}


# ============================================================================
# RULE DISPATCHER: Claim Type → Contradiction Checker
# ============================================================================


def _pair_contradiction(claim: Dict, constraint: Dict) -> bool:
    """
    Deterministic contradiction check for a single (claim, constraint) pair.

    Preconditions (enforced by caller):
      - claim.subject == constraint.subject
      - claim_type is compatible with constraint_type

    Returns True if contradiction found, False if no contradiction.
    Each branch must return explicit True/False (no implicit returns).
    """
    claim_type = (claim.get("claim_type") or "").strip().lower()
    k_type = (constraint.get("constraint_type") or "").strip().lower()

    if claim_type == "event":
        return _event_claim_vs_constraint_contradiction(claim, constraint)
    if claim_type == "capability":
        return _capability_claim_vs_constraint_contradiction(claim, constraint)
    if claim_type == "belief":
        # R3.1: Beliefs are not directly contradicted by constraints
        # (See R3.2 note: optional implied contradiction logic deferred)
        return False
    if claim_type == "assumption":
        return _assumption_claim_vs_constraint_contradiction(claim, constraint)

    # Unknown claim type: conservatively, no contradiction
    return False


# ============================================================================
# RULE R1: Event Contradictions
# ============================================================================

def _event_claim_vs_constraint_contradiction(claim: Dict, constraint: Dict) -> bool:
    """
    Event claims contradicted by constraints via explicit predicate negation
    or temporal conflict.

    Rules:
      R1.1: Direct negation (has_experienced ↔ has_not_experienced)
      R1.2: Presence negation (was_present_at ↔ was_absent_from)
      R1.3: Temporal conflict (before ↔ after on same event)
    """
    c_pred, c_obj, c_time = _extract_pred_obj_time_from_claim(claim)
    k_pred, k_obj, k_time = _extract_pred_obj_time_from_constraint(constraint)

    # R1.1: Direct event negation
    if _same_object(c_obj, k_obj) and _negated_pair(
        c_pred,
        k_pred,
        "has_experienced",
        "has_not_experienced",
    ):
        return True

    # R1.2: Presence vs absence (symmetrical)
    if _same_object(c_obj, k_obj) and _negated_pair(
        c_pred,
        k_pred,
        "was_present_at",
        "was_absent_from",
    ):
        return True

    # R1.3: Temporal conflict on same event (predicate + object match, times conflict)
    if (
        _same_object(c_obj, k_obj)
        and c_pred == k_pred
        and _time_scopes_conflict(c_time, k_time)
    ):
        return True

    # Explicit pass: no contradiction found for this event pair
    return False


# ============================================================================
# RULE R2: Capability Contradictions
# ============================================================================

def _capability_claim_vs_constraint_contradiction(claim: Dict, constraint: Dict) -> bool:
    """
    Capability claims contradicted by constraints via explicit ability negation.

    Rules:
      R2.1: Negation (can_do ↔ cannot_do)
      R2.2: Ability conflict (lacks_ability conflicts with can_do)
    """
    c_pred, c_obj, _ = _extract_pred_obj_time_from_claim(claim)
    k_pred, k_obj, _ = _extract_pred_obj_time_from_constraint(constraint)

    # R2.1: Capability negation (symmetric)
    if _same_object(c_obj, k_obj) and _negated_pair(
        c_pred,
        k_pred,
        "can_do",
        "cannot_do",
    ):
        return True

    # R2.2: Ability absence conflict (symmetric)
    if _same_object(c_obj, k_obj):
        if (c_pred == "lacks_ability" and k_pred == "can_do") or \
           (c_pred == "can_do" and k_pred == "lacks_ability"):
            return True

    # Explicit pass
    return False


# ============================================================================
# RULE R3: Belief Contradictions (Deferred)
# ============================================================================

# R3.1: Beliefs are not directly contradicted by constraints.
# R3.2: Optional belief-implied contradictions deferred (requires safe implication mapping).
# Currently handled by returning False in _pair_contradiction().


# ============================================================================
# RULE R4: Assumption Contradictions
# ============================================================================

def _assumption_claim_vs_constraint_contradiction(claim: Dict, constraint: Dict) -> bool:
    """
    Assumption claims only contradicted by explicit event constraints that
    negate the assumed event. State/capability constraints do not override.

    Rules:
      R4.1: Explicit event contradiction only
      R4.2: No state/capability override
    """
    k_type = (constraint.get("constraint_type") or "").strip().lower()

    # R4.2: Only event constraints can contradict assumptions
    if k_type != "event":
        return False

    c_pred, c_obj, _ = _extract_pred_obj_time_from_claim(claim)
    k_pred, k_obj, _ = _extract_pred_obj_time_from_constraint(constraint)

    # R4.1: Assumption contradicted by explicit event negation
    # (reusing event negation patterns: has_experienced ↔ has_not_experienced, etc.)

    if _same_object(c_obj, k_obj) and _negated_pair(
        c_pred,
        k_pred,
        "has_experienced",
        "has_not_experienced",
    ):
        return True

    if _same_object(c_obj, k_obj) and _negated_pair(
        c_pred,
        k_pred,
        "was_present_at",
        "was_absent_from",
    ):
        return True

    # Explicit pass
    return False


# ============================================================================
# RULE R5: Causal Contradictions (Placeholder)
# ============================================================================

def _causal_contradiction_from_constraints(
    claims: List[Dict],
    constraints: List[Dict],
) -> bool:
    """
    Placeholder for causal contradiction rules (R5.1–R5.2).

    R5.1: If constraint "B depends_on A" exists, claim "B occurred", but no
          evidence for A, contradiction.
    R5.2: Circular dependencies (A depends_on B, B depends_on A) contradiction.

    Current limitation: constraint schema does not explicitly separate A and B
    (causal source vs target). Implementing R5.1 without guessing the mapping
    is ambiguous.

    Conservative approach (now): Do NOT derive contradictions from causal
    constraints alone. Rely on event/capability rules (R1–R2) to detect
    contradictions via explicit predicate/object negation.

    TODO: Extend constraint schema to include explicit (causal_source, causal_target)
          fields, then implement R5.1–R5.2 deterministically.
    """
    # By design: no causal contradiction logic until schema is extended
    return False


# ============================================================================
# INTERNAL HELPERS: Extraction and Comparison
# ============================================================================


def _extract_pred_obj_time_from_claim(claim: Dict) -> tuple:
    """Extract (predicate, object, time_scope) from claim dict."""
    pred = (claim.get("predicate") or "").strip().lower()
    obj_raw = claim.get("object")
    obj = (str(obj_raw).strip()) if obj_raw is not None else None
    time_scope = (claim.get("time_scope") or "").strip().lower()
    return pred, obj, time_scope


def _extract_pred_obj_time_from_constraint(constraint: Dict) -> tuple:
    """Extract (predicate, object, time_scope) from constraint dict."""
    pred = (constraint.get("predicate") or "").strip().lower()
    obj_raw = constraint.get("object")
    obj = (str(obj_raw).strip()) if obj_raw is not None else None
    time_scope = (constraint.get("time_scope") or "").strip().lower()
    return pred, obj, time_scope


def _same_object(a: Optional[str], b: Optional[str]) -> bool:
    """Check if two object references match (both non-None and equal)."""
    return a is not None and b is not None and a == b


def _negated_pair(
    p1: str,
    p2: str,
    base: str,
    negation: str,
) -> bool:
    """
    Check if (p1, p2) forms a negated pair (base, negation) or (negation, base).
    Symmetric: (a, b) and (b, a) both match.
    """
    return (p1 == base and p2 == negation) or (p1 == negation and p2 == base)


def _time_scopes_conflict(c_time: str, k_time: str) -> bool:
    """
    Detect coarse temporal conflict: before ↔ after (symmetric).
    Unknown scopes never conflict (conservative).

    Returns True only if one time scope is 'before' and the other is 'after'.
    """
    if c_time == "unknown" or k_time == "unknown":
        return False

    return (
        (c_time == "before" and k_time == "after")
        or (c_time == "after" and k_time == "before")
    )
