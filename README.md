# Kharagpur Data Science Hackathon 2026 - Track A

## Binary Classification: Story-Backstory Consistency

### Problem Statement
Given a full novel text and a hypothetical backstory for a central character, determine if the backstory is **consistent** (1) or **contradicts** (0) the story.

### Design Principles
- **No truncation**: Process full novel texts (100k+ words)
- **No summarization**: Novels are immutable streams
- **No ML classifiers**: Final decision is deterministic logic
- **LLMs for extraction only**: Extract events, states, causal signals
- **Hypothesis-driven**: Backstory is hypothesis, not fact

### Architecture

```
Ingestion → Segmentation → Extraction → Reasoning → Decision
                              ↓
                          Hypothesis
```

**Modules:**
- `ingestion`: Read novels and backstory
- `segmentation`: Chunk novels for processing
- `extraction`: LLM-based structured extraction (events, states, causality)
- `constraints`: Validate extracted data
- `hypothesis`: Parse backstory into testable hypotheses
- `reasoning`: Deterministic consistency checking
- `orchestration`: Pathway-based pipeline coordination
- `utils`: LLM clients, vector store, configuration

### Technology Stack
- **Framework**: Pathway (dataflow orchestration)
- **LLM Runtime**: Ollama (local)
- **Models**:
  - Mistral 7B Instruct (primary extractor)
  - Qwen2.5 7B Instruct (causality cross-checker)
  - Phi-3 Mini (backstory parser)
- **Vector Store**: FAISS or Pathway

### Installation

```bash
pip install -r requirements.txt
```

**Prerequisites:**
- Python 3.10+
- Ollama installed locally with models:
  ```bash
  ollama pull mistral:7b-instruct
  ollama pull qwen2.5:7b-instruct
  ollama pull phi3:mini
  ```

### Usage

```bash
python main.py --novels_dir <path> --backstory <path> --output results.csv
```

**Arguments:**
- `--novels_dir`: Directory containing novel text files
- `--backstory`: Path to backstory text file
- `--output`: Output CSV file path (default: results.csv)

**Output:**
CSV file with columns: `story_id, label` where label is 0 (contradict) or 1 (consistent)

### Project Status
🚧 **Structure complete, implementation in progress**

Current state: Directory structure and module skeletons created.

### Constraints
- No LangChain
- No paid APIs
- No XGBoost or ML classifiers
- No hidden assumptions
- All logic must be reproducible and deterministic

### Development Notes
- Keep modules modular and testable
- Use TODO comments for unclear specifications
- All prompts and extraction logic TBD
- No code generation, no RAG-as-brain
