"""
Backstory Parser Module
Parses backstory text into atomic, testable claims.

Layer 1 (pure Python):
- `parse_backstory_raw` calls Phi-3 Mini via Hugging Face Transformers exactly once per backstory
  and returns structured claim dicts suitable for deterministic reasoning.

Layer 2 (Pathway ingestion):
- ` ingest_parsed_claims` takes already-parsed claims and converts them into
  a Pathway table. This layer must NOT call any LLMs or perform network I/O.
"""

import json
from typing import List, Dict, Optional

import pathway as pw

from ..utils.hf_llm import StructuredHFLLM, get_model_from_ollama_name

CLAIM_TYPES = {"event", "belief", "capability", "assumption"}

# Module-level model instance
_phi3_model = None

# Allowed predicate vocabulary for structured claims
EVENT_PREDICATES = {
    "has_experienced",
    "has_not_experienced",
    "was_present_at",
    "was_absent_from",
}
CAPABILITY_PREDICATES = {"can_do", "cannot_do", "lacks_ability"}
BELIEF_PREDICATES = {"believes"}
ASSUMPTION_PREDICATES = {"assumes"}

ALLOWED_TIME_SCOPES = {"before", "after", "during", "always", "unknown"}

SYSTEM_PROMPT = (
    "You are a claim structuring system. Extract explicit, testable claim "
    "structure only. If unsure, leave fields empty.\n\n"
    "Input: backstory text for a single character.\n\n"
    "For each atomic, testable claim in the backstory, output a JSON object "
    "with the following fields:\n"
    "- claim_text: exact text span of the claim (verbatim).\n"
    "- claim_type: one of ['event', 'belief', 'capability', 'assumption'].\n"
    "- subject: the main character this claim is about (string, may be empty).\n"
    "- predicate: one of:\n"
    "    Event: has_experienced, has_not_experienced, was_present_at, was_absent_from\n"
    "    Capability: can_do, cannot_do, lacks_ability\n"
    "    Belief: believes\n"
    "    Assumption: assumes\n"
    "  If no predicate fits exactly, use an empty string ''.\n"
    "- object: the target entity/event of the claim (string) or null if unknown.\n"
    "- time_scope: one of ['before', 'after', 'during', 'always', 'unknown'].\n"
    "  Use these only when explicitly stated in the text. Otherwise, use 'unknown'.\n\n"
    "Rules (STRICT):\n"
    "1. Do NOT summarize or interpret.\n"
    "2. Do NOT invent information not present in the text.\n"
    "3. Do NOT normalize or alias names.\n"
    "4. If you cannot determine subject, predicate, object, or time_scope "
    "explicitly, leave them empty as follows:\n"
    "   - subject: ''\n"
    "   - predicate: ''\n"
    "   - object: null\n"
    "   - time_scope: 'unknown'\n"
    "5. claim_text must be a verbatim substring of the backstory.\n\n"
    "Output JSON only in the following format (no explanations):\n"
    "{\n"
    "  \"claims\": [\n"
    "    {\n"
    "      \"claim_text\": \"exact claim text\",\n"
    "      \"claim_type\": \"event|belief|capability|assumption\",\n"
    "      \"subject\": \"...\",\n"
    "      \"predicate\": \"...\",\n"
    "      \"object\": """ + "null" + " or \"...\",\n"
    "      \"time_scope\": \"before|after|during|always|unknown\"\n"
    "    }\n"
    "  ]\n"
    "}"
)


# ---------- LAYER 1: PURE PYTHON + LLM (NO PATHWAY) ----------


def _call_phi3(raw_text: str) -> Dict:
    global _phi3_model
    
    if _phi3_model is None:
        _phi3_model = get_model_from_ollama_name("phi3:mini")

    prompt = f"{SYSTEM_PROMPT}\n\nBACKSTORY:\n{raw_text}"

    try:
        response_text = _phi3_model.generate(prompt, max_length=2048)
    except Exception as e:
        raise RuntimeError(f"HF inference failed: {e}")

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        # Graceful fallback: return empty claims dict if JSON parsing fails
        return {"claims": []}


# ---------- LAYER 1: PURE PARSING LOGIC ----------

def _normalize_predicate(claim_type: str, raw_predicate: str) -> str:
    """Map raw predicate to allowed vocabulary or empty string.

    If predicate is not in the strict vocabulary for its claim_type,
    return an empty string as required by the design.
    """
    p = (raw_predicate or "").strip().lower()
    if not p:
        return ""

    if claim_type == "event" and p in EVENT_PREDICATES:
        return p
    if claim_type == "capability" and p in CAPABILITY_PREDICATES:
        return p
    if claim_type == "belief" and p in BELIEF_PREDICATES:
        return p
    if claim_type == "assumption" and p in ASSUMPTION_PREDICATES:
        return p

    return ""  # unsupported predicate -> empty


def _normalize_time_scope(raw_time_scope: str) -> str:
    """Normalize time_scope to allowed set or 'unknown'."""
    ts = (raw_time_scope or "").strip().lower()
    if ts in ALLOWED_TIME_SCOPES:
        return ts
    return "unknown"


def _parse_claims(story_id: str, raw_backstory: str, model_output: Dict) -> List[Dict]:
    if "claims" not in model_output or not isinstance(model_output["claims"], list):
        # Graceful fallback
        return []

    parsed: List[Dict] = []
    for i, item in enumerate(model_output["claims"]):
        try:
            # claim_text: prefer 'claim_text', fall back to legacy 'text'
            raw_text = item.get("claim_text") or item.get("text") or ""
            text = str(raw_text)
            if not text.strip():
                continue
            if text not in raw_backstory:
                continue

            # claim_type: prefer 'claim_type', fall back to legacy 'type'
            raw_type = item.get("claim_type") or item.get("type") or ""
            ctype = raw_type.strip().lower()
            if ctype not in CLAIM_TYPES:
                continue

            # subject: may be empty if unknown
            subject = (item.get("subject") or "").strip()

            # predicate: normalized against vocabulary, may become empty string
            predicate = _normalize_predicate(ctype, item.get("predicate") or "")

            # object: string or None (null)
            obj_raw = item.get("object", None)
            if obj_raw is None:
                obj = None
            else:
                obj_str = str(obj_raw).strip()
                obj = obj_str if obj_str else None

            # time_scope: normalized, default 'unknown'
            time_scope = _normalize_time_scope(item.get("time_scope") or "")

            parsed.append(
                {
                    "story_id": story_id,
                    "claim_id": f"{story_id}__claim_{i}",
                    "claim_type": ctype,
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "time_scope": time_scope,
                    "claim_text": text,
                }
            )
        except Exception:
            # Skip problematic claim
            continue

    return parsed


# ---------- LAYER 1 PUBLIC API ----------

def parse_backstory_raw(story_id: str, raw_text: str) -> List[Dict]:
    """Parse a single backstory into structured claims (pure Python layer).

    This function:
    - Calls Phi-3 Mini via Hugging Face Transformers exactly once per backstory.
    - Uses `_parse_claims` to normalize and validate the model output.
    - Returns a list of claim dicts with the exact schema required by
      the reasoning engine.
    """
    model_output = _call_phi3(raw_text)
    return _parse_claims(story_id, raw_text, model_output)


# ---------- LAYER 2: PATHWAY INGESTION (NO LLM) ----------


def ingest_parsed_claims(parsed_claims: List[Dict]) -> pw.Table:
    """Ingest already-parsed claims into a Pathway table.

    This function must remain free of any LLM or network calls. It only
    converts the provided list of structured claim dicts into a Pathway
    table suitable for downstream dataflow processing.

    TODO: Implement a concrete Pathway ingestion strategy for list-of-dicts
    once the appropriate table-construction API is confirmed.
    """
    raise NotImplementedError(
        "Pathway ingestion for parsed backstory claims is not implemented yet. "
        "Run `parse_backstory_raw` externally, then ingest claims using the "
        "agreed Pathway table-construction API."
    )
