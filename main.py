"""
Main Entry Point: KDSH 2026 Track A - Story-Backstory Consistency

End-to-end deterministic pipeline:
1. Read novels from directory
2. Segment into 4000-char overlapping chunks
3. Extract constraints (event, state, capability, causal) via Mistral
4. Validate causal constraints via Qwen (strict YES/NO)
5. Parse backstory claims via Phi-3
6. Run deterministic consistency verification engine
7. Write results to CSV (id, story_id, decision)

All inference is CPU-only, deterministic (temp=0, do_sample=False),
and produces bounded outputs. Pathway layer has zero LLM contamination.
Reasoning engine is pure rule-based logic (R0–R7) with no learning.

Usage:
    python main.py --novels_dir Dataset/novels --train Dataset/train.csv \
                   --output results.csv
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

# Internal pipeline modules
from src.ingestion.novel_reader import read_novels
from src.extraction.constraint_extractor import extract_constraints_with_mistral
from src.extraction.causal_validator import validate_causal_with_qwen
from src.hypothesis.backstory_parser import parse_backstory_raw
from src.reasoning.decision_engine import make_decisions
from src.utils.write_results import write_results_csv


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Story-Backstory Consistency Classification (Deterministic, CPU-only)"
    )
    parser.add_argument(
        "--novels_dir",
        type=Path,
        required=True,
        help="Directory containing novel .txt files"
    )

    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help="Path to train.csv (maps id → story info)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results.csv"),
        help="Output CSV file path (default: results.csv)"
    )
    parser.add_argument(
        "--target_character",
        type=str,
        default="",
        help="Target character name (if empty, extract from backstory filenames)"
    )
    return parser.parse_args()


def load_backstories_from_train(train_csv: Path) -> Dict[str, str]:
    """
    Load backstory snippets from train.csv.
    Aggregates all content for each book_name into a single backstory.
    
    Returns mapping of book_name → concatenated content
    """
    train_csv = Path(train_csv)
    
    if not train_csv.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_csv}")
    
    backstories: Dict[str, str] = {}
    
    try:
        with open(train_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError("Train CSV is empty or has no headers")
            
            for row in reader:
                book_name = row.get("book_name", "").strip()
                content = row.get("content", "").strip()
                
                if not book_name:
                    continue
                
                # Aggregate content for each book
                if book_name not in backstories:
                    backstories[book_name] = []
                
                if content:
                    backstories[book_name].append(content)
        
        # Join all content snippets for each book
        backstories_final: Dict[str, str] = {}
        for book_name, snippets in backstories.items():
            backstories_final[book_name] = "\n\n".join(snippets)
    
    except (KeyError, ValueError) as e:
        raise ValueError(f"Invalid train.csv format: {e}")
    except IOError as e:
        raise IOError(f"Failed to read train.csv: {e}")
    
    return backstories_final


def load_train_mapping(train_csv: Path) -> Dict[int, Dict]:
    """
    Load train.csv to map id → {book_name, char, caption, content, label}.
    Returns mapping of id to row dict.
    """
    train_csv = Path(train_csv)
    
    if not train_csv.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_csv}")
    
    mapping: Dict[int, Dict] = {}
    
    try:
        with open(train_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError("Train CSV is empty or has no headers")
            
            for row in reader:
                row_id = int(row["id"])
                mapping[row_id] = row
    except (KeyError, ValueError) as e:
        raise ValueError(f"Invalid train.csv format: {e}")
    except IOError as e:
        raise IOError(f"Failed to read train.csv: {e}")
    
    return mapping


def main():
    """Main execution function: wire and run full pipeline."""
    args = parse_args()
    
    # ------------------------------------------------------------------
    # STEP 0: Validate input paths
    # ------------------------------------------------------------------
    
    if not args.novels_dir.exists():
        raise FileNotFoundError(f"Novels directory not found: {args.novels_dir}")
    if not args.train.exists():
        raise FileNotFoundError(f"Train CSV not found: {args.train}")
    
    
    try:
        backstories = load_backstories_from_train(args.train)
    except (FileNotFoundError, ValueError, IOError) as e:
        sys.exit(1)
    if not backstories:
        raise ValueError("No backstories loaded from train.csv")
    
    # ------------------------------------------------------------------
    # STEP 2: Load train mapping
    # ------------------------------------------------------------------
    try:
        train_mapping = load_train_mapping(args.train)
    except (FileNotFoundError, ValueError, IOError) as e:
        sys.exit(1)
    
    # ------------------------------------------------------------------
    # STEP 3: Read and segment novels
    # ------------------------------------------------------------------
    
    all_segments: List[Dict] = []
    segment_count = 0
    
    try:
        # Read novels directly from filesystem (deterministic)
        from src.segmentation.chunker import segment_text
        
        novels_dir = Path(args.novels_dir)
        for novel_file in sorted(novels_dir.glob("*.txt")):
            story_id = novel_file.stem
            
            # Read and segment
            with open(novel_file, "r", encoding="utf-8") as f:
                raw_text = f.read()
            
            segments_for_story = segment_text(story_id, raw_text)
            all_segments.extend(segments_for_story)
            segment_count += len(segments_for_story)
    except (FileNotFoundError, NotADirectoryError, ValueError, IOError) as e:
        sys.exit(1)
    if segment_count == 0:
        raise ValueError("No segments produced from novels")
    
    # ------------------------------------------------------------------
    # STEP 4: Extract constraints from segments
    # ------------------------------------------------------------------
    
    all_constraints: List[Dict] = []
    constraint_count = 0
    
    try:
        target_character = args.target_character or ""
        
        for segment in all_segments:
            story_id = segment.get("story_id")
            segment_id = segment.get("segment_id")
            segment_text = segment.get("segment_text", "")
            
            # Call Mistral for constraint extraction (deterministic, CPU-only)
            seg_constraints = extract_constraints_with_mistral(
                story_id=story_id,
                segment_id=segment_id,
                segment_text=segment_text,
                target_character=target_character,
            )
            
            # Attach segment_text for causal validation context
            for constraint in seg_constraints:
                constraint["segment_text"] = segment_text
            
            all_constraints.extend(seg_constraints)
            constraint_count += len(seg_constraints)
    except Exception as e:
        sys.exit(1)
    # Allow pipeline to proceed even with zero constraints
    if constraint_count == 0:
        print("Warning: No constraints extracted (models may not return valid JSON)")
    
    # ------------------------------------------------------------------
    # STEP 5: Validate causal constraints
    # ------------------------------------------------------------------
    
    validated_constraints: List[Dict] = []
    causal_count = 0
    causal_valid = 0
    
    try:
        for constraint in all_constraints:
            constraint_type = constraint.get("constraint_type", "").strip().lower()
            
            if constraint_type == "causal":
                causal_count += 1
                # Call Qwen for validation (deterministic, max_length=10, fail-closed)
                is_valid = validate_causal_with_qwen(
                    segment_text=constraint.get("segment_text", ""),
                    constraint_type=constraint_type,
                    subject=constraint.get("subject", ""),
                    predicate=constraint.get("predicate", ""),
                    obj=constraint.get("object"),
                    evidence_text=constraint.get("evidence_text", ""),
                )
                if is_valid:
                    causal_valid += 1
                    validated_constraints.append(constraint)
            else:
                # Non-causal constraints accepted as-is (already validated by extraction)
                validated_constraints.append(constraint)
    except Exception as e:
        sys.exit(1)
    # Proceed with empty constraints if none validated
    if not validated_constraints:
        print("Warning: No validated constraints available")
    
    # ------------------------------------------------------------------
    # STEP 6: Parse backstories
    # ------------------------------------------------------------------
    
    all_claims: List[Dict] = []
    claim_count = 0
    
    try:
        for story_id, raw_backstory in backstories.items():
            claims_for_story = parse_backstory_raw(
                story_id=story_id,
                raw_text=raw_backstory,
            )
            all_claims.extend(claims_for_story)
            claim_count += len(claims_for_story)
    except Exception as e:
        sys.exit(1)
    # Proceed if no claims extracted (will fall back on default logic)
    if not all_claims:
        print("Warning: No claims parsed from backstories")
    
    # ------------------------------------------------------------------
    # STEP 7: Run deterministic reasoning engine
    # ------------------------------------------------------------------
    
    try:
        # Pure Python, rule-based verification (R0–R7)
        story_labels: Dict[str, int] = make_decisions(
            claims=all_claims,
            constraints=validated_constraints,
        )
    except Exception as e:
        sys.exit(1)
    # Allow empty labels dict if reasoning produces no output
    if not story_labels:
        print("Warning: No story labels produced")
    
    # ------------------------------------------------------------------
    # STEP 8: Map labels to output format and write results
    # ------------------------------------------------------------------
    
    try:
        results: List[Dict] = []
        
        for test_id, row in train_mapping.items():
            story_id = row.get("book_name", "")
            # Default to contradict if no label was produced
            label = story_labels.get(story_id, 0)
            decision = "consistent" if label == 1 else "contradict"
            
            results.append({
                "id": test_id,
                "decision": decision,
            })
        
        # Sort by id for deterministic output
        results.sort(key=lambda x: x["id"])
        
        output_path = Path(args.output)
        write_results_csv(output_path, results)
    except Exception as e:
        sys.exit(1)


if __name__ == "__main__":
    main()
