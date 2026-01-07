"""
Chunker Module
Segments raw text into ordered, overlapping character-based segments.
Deterministic, reproducible text slicing only.
No interpretation, no summarization.

Note: Segmentation is pure Python (not inside Pathway operators)
to keep the Pathway layer simple and pure dataflow.
"""


SEGMENT_SIZE = 4000
OVERLAP = 500

assert OVERLAP < SEGMENT_SIZE, "OVERLAP must be smaller than SEGMENT_SIZE"


def segment_text(story_id: str, raw_text: str) -> list:
    """
    Segment text into overlapping chunks.
    
    Args:
        story_id: story identifier
        raw_text: raw text content
        
    Returns:
        List of segment dicts with keys:
          story_id, segment_id, segment_text, char_start, char_end
    """
    segments = []
    text_length = len(raw_text)

    if text_length == 0:
        return segments

    stride = SEGMENT_SIZE - OVERLAP
    index = 0
    position = 0

    while position < text_length:
        char_start = position
        char_end = min(position + SEGMENT_SIZE, text_length)

        segments.append({
            "story_id": story_id,
            "segment_id": f"{story_id}__seg_{index}",
            "segment_text": raw_text[char_start:char_end],
            "char_start": char_start,
            "char_end": char_end,
        })

        index += 1
        position += stride

        if char_end == text_length:
            break

    return segments

