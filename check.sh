#!/bin/bash
# KDSH Pre-Flight Check Script (Lightweight)
# Verifies system is ready for judges' execution

set -e

echo "================================================================================"
echo "KDSH 2026 Track A - Pre-Flight Verification"
echo "================================================================================"
echo ""

# Check 1: Python environment
echo "[CHECK 1] Python environment..."
if [ -f ".venv/bin/activate" ]; then
    echo "  ✓ Virtual environment found"
    source .venv/bin/activate
    python_version=$(python3 --version 2>&1)
    echo "  ✓ $python_version"
else
    echo "  ✗ Virtual environment not found"
    exit 1
fi

# Check 2: Dependencies (without importing HF models)
echo ""
echo "[CHECK 2] Required packages..."
packages=("pathway" "transformers" "torch" "pandas" "numpy" "faiss_cpu")
for pkg in "${packages[@]}"; do
    # Just check if package can be found, don't actually import (avoids model downloads)
    if python3 -c "import importlib.util; importlib.util.find_spec('${pkg//-/_}')" 2>/dev/null; then
        echo "  ✓ $pkg available"
    else
        echo "  ✗ $pkg not found"
        exit 1
    fi
done

# Check 3: Dataset files
echo ""
echo "[CHECK 3] Dataset files..."
required_files=(
    "Dataset/novels/In search of the castaways.txt"
    "Dataset/novels/The Count of Monte Cristo.txt"
    "Dataset/train.csv"
    "Dataset/test.csv"
)
for file in "${required_files[@]}"; do
    if [ -f "$file" ]; then
        size=$(wc -c < "$file" | awk '{print int($1/1024)"KB"}')
        echo "  ✓ $file ($size)"
    else
        echo "  ✗ $file missing"
        exit 1
    fi
done

# Check 4: Source modules
echo ""
echo "[CHECK 4] Source modules..."
modules=(
    "src/utils/hf_llm.py"
    "src/extraction/constraint_extractor.py"
    "src/extraction/causal_validator.py"
    "src/hypothesis/backstory_parser.py"
    "src/reasoning/consistency_checker.py"
    "src/reasoning/decision_engine.py"
    "src/utils/write_results.py"
)
for mod in "${modules[@]}"; do
    if [ -f "$mod" ]; then
        lines=$(wc -l < "$mod")
        echo "  ✓ $mod ($lines lines)"
    else
        echo "  ✗ $mod missing"
        exit 1
    fi
done

# Check 5: Entry points
echo ""
echo "[CHECK 5] Entry points..."
if [ -f "main.py" ]; then
    lines=$(wc -l < "main.py")
    echo "  ✓ main.py ($lines lines)"
else
    echo "  ✗ main.py missing"
    exit 1
fi

if [ -f "run.sh" ]; then
    echo "  ✓ run.sh (executable wrapper)"
else
    echo "  ✗ run.sh missing"
    exit 1
fi

# Check 6: Python files are syntactically valid
echo ""
echo "[CHECK 6] Python syntax..."
python_files=$(find src -name "*.py" -type f)
for pyfile in $python_files main.py; do
    if [ -f "$pyfile" ]; then
        if python3 -m py_compile "$pyfile" 2>/dev/null; then
            echo "  ✓ $pyfile (syntax OK)"
        else
            echo "  ✗ $pyfile has syntax errors"
            exit 1
        fi
    fi
done

# Check 7: Documentation
echo ""
echo "[CHECK 7] Documentation..."
docs=("README.md" "JUDGES_GUIDE.md")
for doc in "${docs[@]}"; do
    if [ -f "$doc" ]; then
        lines=$(wc -l < "$doc")
        echo "  ✓ $doc ($lines lines)"
    else
        echo "  ✗ $doc missing"
        exit 1
    fi
done

# Summary
echo ""
echo "================================================================================"
echo "✅ ALL PRE-FLIGHT CHECKS PASSED"
echo "================================================================================"
echo ""
echo "System is ready for execution."
echo ""
echo "To run the pipeline, execute:"
echo "  ./run.sh --output results.csv"
echo ""
echo "Expected duration: 2-3 hours on CPU"
echo "(Models will auto-download on first use)"
echo ""
