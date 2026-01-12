#!/bin/bash

# Test script for LLM Proxy Comparison

echo "🧪 Testing LLM Proxy Comparison"
echo "================================"
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

# Test 1: Backend Health
echo "1. Testing Backend Health..."
HEALTH=$(curl -s http://localhost:8001/api/health)
if echo "$HEALTH" | grep -q "healthy"; then
    echo -e "${GREEN}✅ Backend is healthy${NC}"
else
    echo -e "${RED}❌ Backend health check failed${NC}"
    exit 1
fi
echo ""

# Test 2: Comparison Endpoint
echo "2. Testing Comparison Endpoint..."
COMPARISON=$(curl -s http://localhost:8001/api/llm-proxy/comparison)
if echo "$COMPARISON" | grep -q "title"; then
    echo -e "${GREEN}✅ Comparison endpoint working${NC}"
    echo "   Title: $(echo $COMPARISON | grep -o '"title":"[^"]*"' | cut -d'"' -f4)"
else
    echo -e "${RED}❌ Comparison endpoint failed${NC}"
    exit 1
fi
echo ""

# Test 3: Proxy Chat Endpoint
echo "3. Testing Proxy Chat Endpoint..."
PROXY_RESPONSE=$(curl -s -X POST http://localhost:8001/api/llm-proxy/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_message": "What was my order status yesterday?",
    "conversation_id": "test_123",
    "top_k_memories": 5
  }')

if echo "$PROXY_RESPONSE" | grep -q "llm_response"; then
    echo -e "${GREEN}✅ Proxy chat endpoint working${NC}"
    MEMORY_COUNT=$(echo "$PROXY_RESPONSE" | grep -o '"memory_count":[0-9]*' | cut -d':' -f2)
    echo "   Memories retrieved: $MEMORY_COUNT"
    CONTEXT_RATIO=$(echo "$PROXY_RESPONSE" | grep -o '"context_expansion_ratio":[0-9.]*' | cut -d':' -f2)
    echo "   Context expansion: ${CONTEXT_RATIO}x"
else
    echo -e "${RED}❌ Proxy chat endpoint failed${NC}"
    echo "Response: $PROXY_RESPONSE"
    exit 1
fi
echo ""

# Test 4: Frontend Accessibility
echo "4. Testing Frontend..."
FRONTEND=$(curl -s http://localhost:5173 | head -1)
if echo "$FRONTEND" | grep -q "html\|HTML"; then
    echo -e "${GREEN}✅ Frontend is accessible${NC}"
else
    echo -e "${YELLOW}⚠️  Frontend might not be running${NC}"
fi
echo ""

echo "================================"
echo -e "${GREEN}✅ All tests passed!${NC}"
echo ""
echo "Next steps:"
echo "  1. Open http://localhost:5173/comparison in your browser"
echo "  2. Enter a test message"
echo "  3. Click 'Compare Direct API vs Proxy'"
echo "  4. View the side-by-side comparison"
echo ""
