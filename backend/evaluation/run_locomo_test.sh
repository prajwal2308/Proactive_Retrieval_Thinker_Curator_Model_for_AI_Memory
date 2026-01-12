#!/bin/bash
# Quick test script for LoCoMo evaluation

echo "=========================================="
echo "LoCoMo Evaluation Test"
echo "=========================================="

# Check if backend is running
echo "Checking if backend is running..."
if curl -s http://localhost:8000/api/ > /dev/null 2>&1; then
    echo "✅ Backend is running"
else
    echo "❌ Backend is not running!"
    echo "Please start the backend first:"
    echo "  cd ML-Project--CS535/backend"
    echo "  uvicorn app.main:app --reload --port 8000"
    exit 1
fi

# Check dependencies
echo ""
echo "Checking dependencies..."
python3 -c "import httpx; print('✅ httpx installed')" 2>/dev/null || echo "❌ httpx not installed (pip install httpx)"
python3 -c "import sklearn; print('✅ scikit-learn installed')" 2>/dev/null || echo "❌ scikit-learn not installed (pip install scikit-learn)"

# Check if LoCoMo dataset exists
echo ""
echo "Checking LoCoMo dataset..."
if [ -f "../locomo/data/locomo10.json" ]; then
    echo "✅ LoCoMo dataset found"
else
    echo "❌ LoCoMo dataset not found"
    echo "Please clone: git clone https://github.com/snap-research/locomo.git"
    exit 1
fi

# Run evaluation
echo ""
echo "Starting LoCoMo evaluation..."
echo "This will test with 1 conversation (first conversation only)"
echo ""

cd "$(dirname "$0")"
python3 locomo_evaluator.py

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "Check results in: evaluation/results/"
echo "=========================================="
