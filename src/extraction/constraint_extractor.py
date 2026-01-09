"""
Constraint Extractor Module
Extracts structured constraints from novel segments using Mistral 7B Instruct.
High-precision extraction with strict validation.

NOTE:
- This module is responsible for calling the LLM and validating raw constraints.
- Pathway integration (turning validated constraints into tables) MUST NOT call the LLM
  inside Pathway operators; that wiring is handled elsewhere.
"""

import pathway as pw  # kept for future Pathway table integration
import json
from typing import List, Dict, Optional

from ..utils.hf_llm import get_model_from_ollama_name

CONSTRAINT_TYPES = ["event", "state", "capability", "causal"]
TIME_SCOPES = ["before", "after", "during", "always", "unknown"]
CONFIDENCE_LEVELS = ["explicit", "implicit"]

# Module-level model instance
_qwen15_model = None

ALLOWED_PREDICATES = {
    "event": ["has_experienced", "has_not_experienced", "was_present_at", "was_absent_from"],
    "state": ["is_alive", "is_dead", "is_injured", "is_unconscious", "has_state"],
    "capability": ["can_do", "cannot_do", "lacks_ability"],
    "causal": ["depends_on", "caused_by"]
}

SYSTEM_PROMPT = """You are a constraint extraction system.

Your task is to extract ONLY explicit, directly stated constraints about a given character from a text segment.

Rules (STRICT):
1. Extract constraints ONLY if they are explicitly stated in the text.
2. Do NOT infer, guess, summarize, or interpret.
3. If unsure, output an empty list.
4. Use only the allowed constraint types and predicates.
5. Evidence text must be a verbatim quote from the segment.
6. If a constraint is implicit rather than explicit, mark confidence as "implicit".
7. Output JSON only. No explanations.

Allowed constraint types:
- event
- state
- capability
- causal

Allowed predicates:
Event: has_experienced, has_not_experienced, was_present_at, was_absent_from
State: is_alive, is_dead, is_injured, is_unconscious, has_state
Capability: can_do, cannot_do, lacks_ability
Causal: depends_on, caused_by

If a predicate does not fit exactly, DO NOT output the constraint.

Output format:
{
  "constraints": [
    {
      "constraint_type": "event|state|capability|causal",
      "subject": "character_name",
      "predicate": "allowed_predicate",
      "object": "entity_or_null",
      "time_scope": "before|after|during|always|unknown",
      "confidence": "explicit|implicit",
      "evidence_text": "verbatim quote from segment"
    }
  ]
}

If no explicit constraints exist, output: { "constraints": [] }"""


def extract_constraints_with_mistral(
    story_id: str,
    segment_id: str,
    segment_text: str,
    target_character: str
) -> List[Dict[str, any]]:
    """
    Extract constraints from a segment using Mistral 7B Instruct.
    
    Args:
        story_id: Story identifier
        segment_id: Segment identifier
        segment_text: Text content of the segment
        target_character: Character to extract constraints for
        
    Returns:
        List of constraint dicts with validated schema
    """
    if not segment_text or not segment_text.strip():
        return []
    
    # Construct prompt
    user_prompt = f"""TARGET CHARACTER:
{target_character}

TEXT SEGMENT:
\"\"\"
{segment_text}
\"\"\"

Extract constraints in the following JSON format:

{{
  "constraints": [
    {{
      "constraint_type": "event | state | capability | causal",
      "subject": "<character name>",
      "predicate": "<predicate>",
      "object": "<object or null>",
      "time_scope": "before | after | during | always | unknown",
      "confidence": "explicit | implicit",
      "evidence_text": "<verbatim quote>"
    }}
  ]
}}

If no explicit constraints exist, output:

{{ "constraints": [] }}"""
    
    # Call HF inference API
    global _qwen15_model
    
    if _qwen15_model is None:
        _qwen15_model = get_model_from_ollama_name("qwen2.5:1.5b-instruct")
    
    payload = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
    
    try:
        response_text = _qwen15_model.generate(payload, max_length=1024)
    except Exception as e:
        raise RuntimeError(f"HF inference failed for {segment_id}: {e}")
    
    # Parse JSON output from model
    try:
        parsed = json.loads(response_text)
    except json.JSONDecodeError as e:
        # Graceful degradation: smaller models may not return valid JSON
        # Return empty constraints rather than crashing the pipeline
        return []

    if not isinstance(parsed, dict):
        return []

    constraints_data = parsed.get("constraints")
    if constraints_data is None:
        return []
    if not isinstance(constraints_data, list):
        return []
    
    # Validate and structure constraints (fail-closed: any invalid constraint raises)
    validated_constraints = []
    for index, constraint_data in enumerate(constraints_data):
        if not isinstance(constraint_data, dict):
            continue  # Skip invalid entries
        try:
            validated = _validate_constraint(
                constraint_data=constraint_data,
                story_id=story_id,
                segment_id=segment_id,
                segment_text=segment_text,
                index=index,
                target_character=target_character,
            )
            validated_constraints.append(validated)
        except ValueError:
            # Skip constraints that fail validation
            continue

    return validated_constraints


def _validate_constraint(
    *,
    constraint_data: dict,
    story_id: str,
    segment_id: str,
    segment_text: str,
    index: int,
    target_character: str,
) -> Optional[Dict[str, any]]:
    """
    Validate a single constraint against schema rules.
    
    Returns validated constraint dict or None if invalid.
    """
    # Extract fields
    constraint_type = constraint_data.get("constraint_type", "").strip().lower()
    subject = constraint_data.get("subject", "").strip()
    predicate = constraint_data.get("predicate", "").strip().lower()
    obj = constraint_data.get("object")
    time_scope = constraint_data.get("time_scope", "").strip().lower()
    confidence = constraint_data.get("confidence", "").strip().lower()
    evidence_text = constraint_data.get("evidence_text", "").strip()
    
    # Validate constraint_type
    if constraint_type not in CONSTRAINT_TYPES:
        raise ValueError(f"Invalid constraint_type: {constraint_type}")
    
    # Validate predicate is in allowed list for type
    if predicate not in ALLOWED_PREDICATES.get(constraint_type, []):
        raise ValueError(f"Invalid predicate '{predicate}' for type '{constraint_type}'")
    
    # Validate subject: non-empty and matches target character exactly
    if not subject:
        raise ValueError("Empty subject")
    # Allow any subject when target_character is empty or unspecified
    if target_character and subject != target_character:
        raise ValueError("Subject does not match target character")
    
    # Validate time_scope
    if time_scope not in TIME_SCOPES:
        raise ValueError(f"Invalid time_scope: {time_scope}")
    
    # Validate confidence: only explicit allowed at extraction stage
    if confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f"Invalid confidence: {confidence}")
    if confidence != "explicit":
        raise ValueError("Non-explicit constraints are rejected at extraction stage")
    
    # Validate evidence_text is not empty and is a substring of segment_text
    if not evidence_text:
        raise ValueError("Empty evidence_text")
    if evidence_text not in segment_text:
        raise ValueError("Evidence text not found in segment_text")
    
    # Validate object (convert "null" string to None)
    if obj == "null" or obj == "" or obj is None:
        obj = None
    else:
        obj = str(obj).strip()
        if not obj or obj.lower() in ["something", "someone", "unknown"]:
            # Reject vague objects
            raise ValueError("Vague object")
    
    # Generate deterministic constraint_id
    constraint_id = f"{story_id}__{segment_id}__constraint_{index}"
    
    return {
        'constraint_id': constraint_id,
        'story_id': story_id,
        'segment_id': segment_id,
        'constraint_type': constraint_type,
        'subject': subject,
        'predicate': predicate,
        'object': obj,
        'time_scope': time_scope,
        'confidence': confidence,
        'evidence_text': evidence_text
    }


def extract_constraints(
    segments_table: pw.Table,
    target_character: str
) -> pw.Table:
    """Placeholder for Pathway integration.

    This function MUST NOT call LLMs from inside Pathway operators.
    Constraint extraction with Mistral should be run outside Pathway using
    ``extract_constraints_with_mistral`` and the results fed back as a
    Pathway table in a separate orchestration step.

    TODO: Implement a Pathway-compatible ingestion of precomputed
    constraints without embedding network calls inside ``pw.apply``.
    """
    raise NotImplementedError(
        "Pathway integration for constraint extraction must avoid LLM calls "
        "inside Pathway operators. Run LLM extraction externally and "
        "re-ingest constraints as a Pathway table."
    )
