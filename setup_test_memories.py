#!/usr/bin/env python3
"""
Script to set up REAL-WORLD conversational memories for demonstrating the LLM Proxy

This script stores natural conversation memories that show how users actually
interact with LLMs - not database queries, but real conversations with context,
follow-up questions, and references to previous discussions.
"""

import requests
import json
import time

API_BASE = "http://localhost:8001/api"

# REAL-WORLD conversational memories - how users actually talk to LLMs
TEST_MEMORIES = [
    # Real Conversation: User discussing ML project
    {
        "conversation_id": "user_chat_001",
        "turn_id": 1,
        "text": "I'm working on a machine learning project for image classification. I'm using Python and TensorFlow. The dataset has 10,000 images across 5 categories.",
        "metadata": {"scenario": "real_conversation", "category": "project_discussion"}
    },
    {
        "conversation_id": "user_chat_001",
        "turn_id": 2,
        "text": "I'm getting overfitting issues. The training accuracy is 95% but validation accuracy is only 70%. I tried dropout and data augmentation but it's not helping much.",
        "metadata": {"scenario": "real_conversation", "category": "problem_solving"}
    },
    {
        "conversation_id": "user_chat_001",
        "turn_id": 3,
        "text": "You suggested I try early stopping and reduce model complexity. I implemented that and validation accuracy improved to 78%. Thanks!",
        "metadata": {"scenario": "real_conversation", "category": "follow_up"}
    },
    
    # Real Conversation: User learning about neural networks
    {
        "conversation_id": "user_chat_002",
        "turn_id": 1,
        "text": "I'm new to neural networks. Can you explain what a backpropagation algorithm does?",
        "metadata": {"scenario": "real_conversation", "category": "learning"}
    },
    {
        "conversation_id": "user_chat_002",
        "turn_id": 2,
        "text": "You explained that backpropagation calculates gradients by working backwards through the network. I understand the concept now but I'm confused about how the chain rule applies here.",
        "metadata": {"scenario": "real_conversation", "category": "clarification"}
    },
    {
        "conversation_id": "user_chat_002",
        "turn_id": 3,
        "text": "You gave me a great example with a simple 2-layer network. The chain rule makes sense now - each layer's gradient depends on the next layer's gradient. I'm going to implement this from scratch to practice.",
        "metadata": {"scenario": "real_conversation", "category": "understanding"}
    },
    
    # Real Conversation: User discussing code
    {
        "conversation_id": "user_chat_003",
        "turn_id": 1,
        "text": "I'm building a REST API using FastAPI. I have endpoints for users, products, and orders. I'm using SQLAlchemy for the database.",
        "metadata": {"scenario": "real_conversation", "category": "code_discussion"}
    },
    {
        "conversation_id": "user_chat_003",
        "turn_id": 2,
        "text": "You recommended I use dependency injection for database sessions and add request validation with Pydantic. I implemented both and the code is much cleaner now.",
        "metadata": {"scenario": "real_conversation", "category": "implementation"}
    },
    {
        "conversation_id": "user_chat_003",
        "turn_id": 3,
        "text": "Now I'm getting an error when trying to create a new order. The error says 'relationship not loaded'. What does that mean?",
        "metadata": {"scenario": "real_conversation", "category": "debugging"}
    },
    
    # Real Conversation: User asking follow-up questions
    {
        "conversation_id": "user_chat_004",
        "turn_id": 1,
        "text": "What's the difference between supervised and unsupervised learning?",
        "metadata": {"scenario": "real_conversation", "category": "question"}
    },
    {
        "conversation_id": "user_chat_004",
        "turn_id": 2,
        "text": "You explained that supervised learning uses labeled data while unsupervised finds patterns in unlabeled data. Can you give me a real-world example of unsupervised learning?",
        "metadata": {"scenario": "real_conversation", "category": "follow_up"}
    },
    {
        "conversation_id": "user_chat_004",
        "turn_id": 3,
        "text": "You mentioned customer segmentation as an example. That makes sense - grouping customers by behavior without predefined categories. I want to try this for my e-commerce site.",
        "metadata": {"scenario": "real_conversation", "category": "application"}
    },
    
    # Real Conversation: User discussing performance problem
    {
        "conversation_id": "user_chat_005",
        "turn_id": 1,
        "text": "My model is taking too long to train. It's been running for 3 hours and only completed 10 epochs. The dataset has 50,000 samples.",
        "metadata": {"scenario": "real_conversation", "category": "performance"}
    },
    {
        "conversation_id": "user_chat_005",
        "turn_id": 2,
        "text": "You suggested I check if I'm using GPU acceleration and increase batch size. I was using CPU and batch size of 8. I switched to GPU and batch size 64, and training is 10x faster now!",
        "metadata": {"scenario": "real_conversation", "category": "solution"}
    }
]

def store_memory(memory_data):
    """Store a single memory"""
    try:
        response = requests.post(
            f"{API_BASE}/memory/store",
            json=memory_data,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            if result.get('is_duplicate'):
                return {'status': 'duplicate', 'memory_id': result.get('memory_id')}
            return {'status': 'success', 'memory_id': result.get('memory_id')}
        else:
            return {'status': 'error', 'error': response.text}
    except Exception as e:
        return {'status': 'error', 'error': str(e)}

def main():
    print("=" * 80)
    print("Setting up REAL-WORLD conversational memories for LLM Proxy")
    print("=" * 80)
    print()
    print("These are NATURAL CONVERSATIONS - not database queries!")
    print("They show how users actually interact with LLMs:")
    print("  - Follow-up questions")
    print("  - References to previous discussions")
    print("  - Vague references ('that error', 'the one about')")
    print("  - Context-dependent questions")
    print()
    
    # Check if backend is running
    try:
        health = requests.get(f"http://localhost:8001/api/health", timeout=5)
        if health.status_code != 200:
            print("❌ Backend is not responding. Please start the backend first.")
            return
    except Exception as e:
        print(f"❌ Cannot connect to backend: {e}")
        print("   Make sure backend is running on http://localhost:8001")
        return
    
    print(f"✅ Backend is running")
    print()
    
    # Store memories
    print(f"Storing {len(TEST_MEMORIES)} real-world conversational memories...")
    print()
    
    results = {
        'success': 0,
        'duplicate': 0,
        'error': 0
    }
    
    for i, memory in enumerate(TEST_MEMORIES, 1):
        print(f"[{i}/{len(TEST_MEMORIES)}] Storing: {memory['text'][:60]}...")
        result = store_memory(memory)
        
        if result['status'] == 'success':
            print(f"   ✅ Stored (ID: {result['memory_id']})")
            results['success'] += 1
        elif result['status'] == 'duplicate':
            print(f"   ⚠️  Duplicate (already exists)")
            results['duplicate'] += 1
        else:
            print(f"   ❌ Error: {result.get('error', 'Unknown error')}")
            results['error'] += 1
        
        # Small delay to avoid overwhelming the API
        time.sleep(0.5)
    
    print()
    print("=" * 80)
    print("Summary:")
    print(f"  ✅ Successfully stored: {results['success']}")
    print(f"  ⚠️  Duplicates (skipped): {results['duplicate']}")
    print(f"  ❌ Errors: {results['error']}")
    print("=" * 80)
    print()
    
    # Test retrieval
    print("Testing memory retrieval with REAL conversational queries...")
    print()
    
    test_queries = [
        {
            "query": "Can you remind me what we discussed about my overfitting problem?",
            "conversation_id": "user_chat_001",
            "expected": "Should retrieve conversation about ML project and overfitting solutions"
        },
        {
            "query": "I'm still confused about the chain rule. Can you explain it again?",
            "conversation_id": "user_chat_002",
            "expected": "Should retrieve previous discussion about backpropagation and chain rule"
        },
        {
            "query": "What was that error you helped me fix? The one about relationships?",
            "conversation_id": "user_chat_003",
            "expected": "Should retrieve discussion about SQLAlchemy relationship error"
        },
        {
            "query": "Tell me more about that customer segmentation example you mentioned",
            "conversation_id": "user_chat_004",
            "expected": "Should retrieve discussion about unsupervised learning and customer segmentation"
        },
        {
            "query": "How did we fix the slow training issue?",
            "conversation_id": "user_chat_005",
            "expected": "Should retrieve discussion about GPU acceleration and batch size optimization"
        }
    ]
    
    for test in test_queries:
        print(f"Query: '{test['query']}'")
        try:
            response = requests.post(
                f"{API_BASE}/llm-proxy/chat",
                json={
                    "user_message": test['query'],
                    "conversation_id": test['conversation_id'],
                    "top_k_memories": 5,
                    "min_relevance_score": 0.2
                },
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                memory_count = data.get('memory_count', 0)
                print(f"   ✅ Retrieved {memory_count} memories")
                if memory_count > 0:
                    print(f"   📝 First memory: {data['retrieved_memories'][0]['text'][:80]}...")
                    print(f"   📊 Relevance: {data['retrieved_memories'][0]['relevance_score']:.2f}")
                else:
                    print(f"   ⚠️  No memories retrieved (might need lower relevance threshold)")
            else:
                print(f"   ❌ Error: {response.status_code}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
        print()
    
    print("=" * 80)
    print("✅ Setup complete!")
    print()
    print("Next steps:")
    print("  1. Open http://localhost:5173/comparison in your browser")
    print("  2. Try these REAL-WORLD conversational queries:")
    print("     - 'Can you remind me what we discussed about my overfitting problem?' (conversation_id: user_chat_001)")
    print("     - 'I'm still confused about the chain rule. Can you explain it again?' (conversation_id: user_chat_002)")
    print("     - 'What was that error you helped me fix? The one about relationships?' (conversation_id: user_chat_003)")
    print("     - 'Tell me more about that customer segmentation example you mentioned' (conversation_id: user_chat_004)")
    print("     - 'How did we fix the slow training issue?' (conversation_id: user_chat_005)")
    print("  3. These show how the proxy helps with NATURAL CONVERSATIONS, not just database queries!")
    print("=" * 80)

if __name__ == "__main__":
    main()
