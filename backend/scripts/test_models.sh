#!/bin/bash

echo "Testing Thinker-Curator Models..."
echo "=================================="

# Test 1: Short
echo -e "\n1. Short text:"
curl -s -X POST http://localhost:8001/api/agents/negotiate \
  -H "Content-Type: application/json" \
  -d '{"text":"Hi"}' | jq '.thinker_score, .curator_score, .decision'

# Test 2: Technical
echo -e "\n2. Technical content:"
curl -s -X POST http://localhost:8001/api/agents/negotiate \
  -H "Content-Type: application/json" \
  -d '{"text":"Machine learning uses neural networks for pattern recognition."}' | jq '.thinker_score, .curator_score, .decision'

# Test 3: Long detailed
echo -e "\n3. Long detailed explanation:"
curl -s -X POST http://localhost:8001/api/agents/negotiate \
  -H "Content-Type: application/json" \
  -d '{"text":"The sky appears blue because of Rayleigh scattering, where shorter wavelengths of light are scattered more than longer wavelengths by molecules in the atmosphere."}' | jq '.thinker_score, .curator_score, .decision'

echo -e "\n=================================="
echo "Test complete!"
