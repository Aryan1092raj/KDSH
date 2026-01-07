#!/bin/bash
# KDSH 2026 Track A - Complete Execution Script
# Runs the full story-backstory consistency pipeline
# 
# Usage: ./run.sh [--output results.csv]

set -e

# Configuration
NOVELS_DIR="${NOVELS_DIR:-Dataset/novels}"
TRAIN_CSV="${TRAIN_CSV:-Dataset/train.csv}"
OUTPUT_CSV="${OUTPUT_CSV:-results.csv}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --output)
            OUTPUT_CSV="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

echo "================================================================================"
echo "KDSH 2026 TRACK A: Story-Backstory Consistency Classification"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  Novels dir: $NOVELS_DIR"
echo "  Train CSV:  $TRAIN_CSV"
echo "  Output:     $OUTPUT_CSV"
echo ""

# Activate virtual environment if available
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
    echo "✓ Virtual environment activated"
fi

# Run pipeline
echo ""
echo "Launching pipeline (deterministic, CPU-only, no learning)..."
python3 main.py \
    --novels_dir "$NOVELS_DIR" \
    --train "$TRAIN_CSV" \
    --output "$OUTPUT_CSV"

echo ""
echo "Results written to: $OUTPUT_CSV"
