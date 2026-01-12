#!/usr/bin/env python3
"""Test script for proactive retrieval relevance scoring"""
import requests
import json
import time
from typing import List, Dict

API_BASE = "http://localhost:8001/api"

def print_section(title: str):
    """Print a section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

def store_memory(text: str, conversation_id: str = "test-session") -> Dict:
    """Store a memory"""
    response = requests.post(
        f"{API_BASE}/memory/store",
        json={
            "conversation_id": conversation_id,
            "turn_id": str(int(time.time() * 1000)),
            "text": text,
            "metadata": {"test": True}
        }
    )
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error storing memory: {response.status_code} - {response.text}")
        return None

def retrieve_memories(context: str, top_k: int = 5, min_score: float = 0.5) -> Dict:
    """Retrieve memories for a context"""
    response = requests.post(
        f"{API_BASE}/proactive/retrieve",
        json={
            "context": context,
            "top_k": top_k,
            "min_score": min_score
        }
    )
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Error retrieving memories: {response.status_code} - {response.text}")
        return None

def test_relevance(context: str, expected_keywords: List[str], description: str):
    """Test if retrieved memories are relevant to context"""
    print_section(f"Test: {description}")
    print(f"Context: {context}")
    print(f"Expected keywords/topics: {', '.join(expected_keywords)}")
    print("\nRetrieving memories...")
    
    result = retrieve_memories(context, top_k=5, min_score=0.3)
    
    if not result:
        print("❌ Failed to retrieve memories")
        return False
    
    memories = result.get('memories', [])
    print(f"\n📊 Retrieved {len(memories)} memories (out of {result.get('total_available', 0)} available)")
    
    if len(memories) == 0:
        print("⚠️  No memories retrieved - might need to store memories first")
        return False
    
    print("\n" + "-"*80)
    print("Retrieved Memories (ranked by relevance):")
    print("-"*80)
    
    relevant_count = 0
    for i, item in enumerate(memories, 1):
        memory_text = item['memory']['text']
        relevance = item['relevance_score']
        explanation = item['explanation']
        
        # Check if memory contains expected keywords
        memory_lower = memory_text.lower()
        context_lower = context.lower()
        
        # Simple relevance check
        keyword_matches = sum(1 for kw in expected_keywords if kw.lower() in memory_lower)
        context_word_overlap = len(set(context_lower.split()) & set(memory_lower.split()))
        
        is_relevant = keyword_matches > 0 or context_word_overlap > 2
        
        status = "✅ RELEVANT" if is_relevant else "❌ NOT RELEVANT"
        if is_relevant:
            relevant_count += 1
        
        print(f"\n{i}. {status} | Relevance: {relevance:.2%}")
        print(f"   Memory: {memory_text[:100]}...")
        print(f"   Explanation: {explanation[:80]}...")
        print(f"   Keyword matches: {keyword_matches}/{len(expected_keywords)}")
        print(f"   Word overlap: {context_word_overlap} words")
        print(f"   Thinker: {item['thinker_relevance']:.2f} | Curator: {item['curator_relevance']:.2f}")
    
    print("\n" + "-"*80)
    relevance_rate = relevant_count / len(memories) if memories else 0
    print(f"📈 Relevance Rate: {relevant_count}/{len(memories)} ({relevance_rate:.1%})")
    
    if relevance_rate >= 0.6:
        print("✅ GOOD: Most memories are relevant")
        return True
    elif relevance_rate >= 0.4:
        print("⚠️  MODERATE: Some memories are relevant, but could be better")
        return False
    else:
        print("❌ POOR: Most memories are not relevant - relevance calculation needs improvement")
        return False

def main():
    """Run comprehensive relevance tests"""
    print("🧪 PROACTIVE RETRIEVAL RELEVANCE TEST")
    print("="*80)
    print("\nThis script tests if proactive retrieval returns relevant memories.")
    print("It will store test memories and then test retrieval with various contexts.\n")
    
    # Check if API is running
    try:
        response = requests.get(f"{API_BASE}/health", timeout=2)
        if response.status_code != 200:
            print("❌ API is not responding. Make sure backend is running:")
            print("   cd backend && source venv/bin/activate && python -m uvicorn app.main:app --reload")
            return
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to API at {API_BASE}")
        print("   Make sure backend is running on port 8001")
        return
    
    print("✅ API is running\n")
    
    # Store test memories with different topics
    print_section("Step 1: Storing Test Memories")
    
    test_memories = [
        {
            "text": "Machine learning models require careful hyperparameter tuning. Use learning rate 0.001, batch size 32, and 3 epochs for optimal performance.",
            "topic": "machine learning"
        },
        {
            "text": "Database connection string format: postgresql://user:password@host:5432/dbname. Always use environment variables for credentials.",
            "topic": "database"
        },
        {
            "text": "API authentication must use JWT tokens with 15-minute expiration. Store secret key in environment variables, never in code.",
            "topic": "authentication"
        },
        {
            "text": "The weather is nice today. Perfect for a walk in the park.",
            "topic": "weather"
        },
        {
            "text": "Python is a high-level programming language. It's great for data science and machine learning applications.",
            "topic": "programming"
        },
        {
            "text": "To deploy the application, run: docker build -t myapp . && docker run -p 8000:8000 myapp",
            "topic": "deployment"
        },
        {
            "text": "Neural networks use layers of interconnected nodes to process information. Deep learning uses multiple hidden layers.",
            "topic": "neural networks"
        },
        {
            "text": "Hello, how are you doing today?",
            "topic": "greeting"
        }
    ]
    
    stored_count = 0
    for mem in test_memories:
        result = store_memory(mem["text"], "test-session")
        if result:
            stored_count += 1
            print(f"✅ Stored: {mem['topic']} - {mem['text'][:50]}...")
        else:
            print(f"❌ Failed to store: {mem['topic']}")
        time.sleep(0.1)  # Small delay
    
    print(f"\n📦 Stored {stored_count}/{len(test_memories)} test memories")
    
    if stored_count == 0:
        print("❌ No memories stored. Cannot test retrieval.")
        return
    
    # Wait a bit for storage to complete
    print("\n⏳ Waiting 2 seconds for storage to complete...")
    time.sleep(2)
    
    # Test cases
    print_section("Step 2: Testing Relevance")
    
    test_cases = [
        {
            "context": "I need to configure machine learning hyperparameters for training",
            "expected": ["machine learning", "hyperparameter", "learning rate", "batch size"],
            "description": "ML Configuration Query"
        },
        {
            "context": "How do I connect to the database?",
            "expected": ["database", "connection", "postgresql"],
            "description": "Database Connection Query"
        },
        {
            "context": "I'm working on API security and need to implement authentication",
            "expected": ["authentication", "API", "JWT", "token"],
            "description": "Authentication Query"
        },
        {
            "context": "What programming language should I use for data science?",
            "expected": ["Python", "programming", "data science"],
            "description": "Programming Language Query"
        },
        {
            "context": "How do I deploy my application using Docker?",
            "expected": ["deploy", "docker", "application"],
            "description": "Deployment Query"
        },
        {
            "context": "Explain how neural networks work",
            "expected": ["neural network", "deep learning", "layers"],
            "description": "Neural Networks Query"
        },
        {
            "context": "The weather forecast says it will rain tomorrow",
            "expected": ["weather"],
            "description": "Weather Query (should NOT retrieve technical memories)"
        },
        {
            "context": "Hello there, how are you?",
            "expected": ["greeting", "hello"],
            "description": "Greeting Query (should NOT retrieve technical memories)"
        }
    ]
    
    results = []
    for test_case in test_cases:
        is_good = test_relevance(
            test_case["context"],
            test_case["expected"],
            test_case["description"]
        )
        results.append((test_case["description"], is_good))
        time.sleep(0.5)  # Small delay between tests
    
    # Summary
    print_section("Test Summary")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"Tests Passed: {passed}/{total} ({passed/total:.1%})")
    print("\nDetailed Results:")
    for desc, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status}: {desc}")
    
    print("\n" + "="*80)
    if passed / total >= 0.7:
        print("✅ OVERALL: Relevance scoring is working well")
    elif passed / total >= 0.5:
        print("⚠️  OVERALL: Relevance scoring needs improvement")
    else:
        print("❌ OVERALL: Relevance scoring is not working properly")
        print("\nRecommendations:")
        print("  1. Improve relevance calculation (use semantic embeddings)")
        print("  2. Add keyword matching")
        print("  3. Use topic modeling")
        print("  4. Check if models are scoring correctly")
    print("="*80)

if __name__ == "__main__":
    main()







