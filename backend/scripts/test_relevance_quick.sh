#!/bin/bash
# Quick test script for proactive retrieval relevance

cd "$(dirname "$0")"

echo "🧪 Quick Proactive Retrieval Relevance Test"
echo "============================================"
echo ""

# Check if API is running
if ! curl -s http://localhost:8001/api/health > /dev/null 2>&1; then
    echo "❌ Backend API is not running!"
    echo "   Start it with: cd backend && source venv/bin/activate && python -m uvicorn app.main:app --reload"
    exit 1
fi

echo "✅ Backend is running"
echo ""

# Activate venv if available
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run the test script
python3 test_proactive_retrieval.py







