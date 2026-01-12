#!/bin/bash
# Smoke test script for Thinker-Curator API

set -e

BASE_URL="http://localhost:8001"

echo "========================================"
echo "Thinker-Curator System Smoke Test"
echo "========================================"
echo ""

# Test 1: Health Check
echo "Test 1: Health Check"
response=$(curl -s -w "\n%{http_code}" "${BASE_URL}/api/health")
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Health check passed"
else
    echo "✗ Health check failed (HTTP $http_code)"
    exit 1
fi
echo ""

# Test 2: Root Endpoint
echo "Test 2: Root Endpoint"
response=$(curl -s -w "\n%{http_code}" "${BASE_URL}/api/")
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Root endpoint passed"
else
    echo "✗ Root endpoint failed (HTTP $http_code)"
    exit 1
fi
echo ""

# Test 3: Agents Status
echo "Test 3: Agents Status"
response=$(curl -s -w "\n%{http_code}" "${BASE_URL}/api/agents/status")
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Agents status passed"
    body=$(echo "$response" | head -n-1)
    echo "Response: $body"
else
    echo "✗ Agents status failed (HTTP $http_code)"
    exit 1
fi
echo ""

# Test 4: Negotiate Endpoint
echo "Test 4: Negotiate Endpoint"
response=$(curl -s -w "\n%{http_code}" -X POST "${BASE_URL}/api/agents/negotiate" \
    -H "Content-Type: application/json" \
    -d '{"text": "Machine learning is transforming healthcare and improving patient outcomes.", "strategy": "weighted"}')
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Negotiate endpoint passed"
    body=$(echo "$response" | head -n-1)
    echo "Response: $body" | python3 -m json.tool || echo "$body"
    
    # Validate response structure
    if echo "$body" | grep -q '"thinker_score"' && \
       echo "$body" | grep -q '"curator_score"' && \
       echo "$body" | grep -q '"final_score"' && \
       echo "$body" | grep -q '"decision"' && \
       echo "$body" | grep -q '"rationale"'; then
        echo "✓ Response structure is valid"
    else
        echo "✗ Response structure is invalid"
        exit 1
    fi
else
    echo "✗ Negotiate endpoint failed (HTTP $http_code)"
    exit 1
fi
echo ""

# Test 5: Thinker Endpoint
echo "Test 5: Thinker Endpoint"
response=$(curl -s -w "\n%{http_code}" -X POST "${BASE_URL}/api/agents/thinker" \
    -H "Content-Type: application/json" \
    -d '{"text": "Artificial intelligence is revolutionizing the tech industry."}')
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Thinker endpoint passed"
else
    echo "✗ Thinker endpoint failed (HTTP $http_code)"
    exit 1
fi
echo ""

# Test 6: Curator Endpoint
echo "Test 6: Curator Endpoint"
response=$(curl -s -w "\n%{http_code}" -X POST "${BASE_URL}/api/agents/curator" \
    -H "Content-Type: application/json" \
    -d '{"text": "This is an important message that should be remembered."}')
http_code=$(echo "$response" | tail -n1)
if [ "$http_code" -eq 200 ]; then
    echo "✓ Curator endpoint passed"
else
    echo "✗ Curator endpoint failed (HTTP $http_code)"
    exit 1
fi
echo ""

echo "========================================"
echo "All smoke tests passed! ✓"
echo "========================================"
