"""
Causal Validator Module
Validates proposed causal constraints using Qwen2.5 0.5B Instruct.
Strict YES/NO validation only.

NOTE:
- This module MUST NOT contain any Pathway logic.
- It provides a pure Python helper for causal validation via Qwen.
- Pathway orchestration and joins are handled elsewhere.
"""

from ..utils.hf_llm import get_model_from_ollama_name

MODEL_NAME = "qwen2.5:0.5b-instruct"
_qwen_model = None


VALIDATION_PROMPT_TEMPLATE = """You are a causal relationship validator.

Your task is to determine if a proposed causal relationship is explicitly stated in a text segment.

Rules:
1. Answer ONLY "YES" or "NO"
2. Answer "YES" if the causal relationship is explicitly stated in the text
3. Answer "NO" if the relationship is not explicitly stated, implied, or unclear
4. Do not provide explanations
5. Output only the word "YES" or "NO"

TEXT SEGMENT:
\"\"\"
{segment_text}
\"\"\"

PROPOSED CAUSAL RELATIONSHIP:
Subject: {subject}
Predicate: {predicate}
Object: {object}
Evidence: {evidence_text}

QUESTION:
Is this causal relationship explicitly stated in the text segment?

Answer (YES or NO only):"""


def validate_causal_with_qwen(
    *,
    segment_text: str,
    constraint_type: str,
    subject: str,
    predicate: str,
    obj: str | None,
    evidence_text: str,
) -> bool:
    """Validate a proposed causal constraint using Qwen2.5 0.5B Instruct.

    This function performs a single HF Transformers inference call and returns True
    only if Qwen responds with an exact "YES".
    """
    global _qwen_model
    
    if _qwen_model is None:
        _qwen_model = get_model_from_ollama_name(MODEL_NAME)
    
    # Defensive: only process causal constraints
    if constraint_type != "causal":
        return False

    # Construct validation prompt
    prompt = VALIDATION_PROMPT_TEMPLATE.format(
        segment_text=segment_text,
        subject=subject,
        predicate=predicate,
        object=obj if obj is not None else "null",
        evidence_text=evidence_text,
    )

    try:
        response_text = _qwen_model.generate(prompt, max_length=10)
    except Exception:
        # Fail closed on any inference error
        return False

    # Strict validation: accept ONLY if response is exactly "YES"
    return response_text.strip().upper() == "YES"
