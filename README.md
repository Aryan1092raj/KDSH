# KDSH 2026 Track A – Story Consistency Checker

## What This System Does
A deterministic, CPU-only system that checks whether a novel violates its own backstory.
Outputs a binary label per test example:
- `consistent`
- `contradict`

No training. No finetuning. No agents.

## High-Level Pipeline
1. Read novels and backstories
2. Deterministic text chunking
3. Structured constraint extraction (HuggingFace LLMs, bounded, temp=0)
4. Backstory claim parsing (HuggingFace LLMs, bounded, temp=0)
5. Pure rule-based consistency checking
6. Output `results.csv`

## Use of Pathway
Pathway is used as a structural orchestration layer for ingestion and segmentation.
No LLM calls occur inside Pathway operators.

## Models Used (CPU-only)
- **Phi-3 Mini** – backstory parsing
- **Qwen2.5 1.5B** – constraint extraction
- **Qwen2.5 0.5B** – causal validation (YES/NO only)

Models are downloaded automatically from HuggingFace on first run.

## Determinism & Reproducibility
- CPU-only execution
- temperature = 0
- do_sample = False
- Fixed chunking (4000 chars)
- Same input → identical output

## How to Run
```bash
pip install -r requirements.txt
python main.py --novels_dir Dataset/novels --train Dataset/train.csv --output results.csv
```

**Fast mode (for testing):**
```bash
python main_fast.py --novels_dir Dataset/novels --train Dataset/train.csv --output results.csv
```

## Output Format
CSV with columns: `id,decision`

Example:
```
id,decision
1,consistent
2,contradict
3,consistent
```

## Key Technical Details
- **Bounded inference:** max_length enforced on all LLM calls
- **Graceful degradation:** Empty extractions handled without failure
- **Sorted output:** Results sorted by id for determinism
- **No learning:** Pure symbolic reasoning rules (no ML classifier)


