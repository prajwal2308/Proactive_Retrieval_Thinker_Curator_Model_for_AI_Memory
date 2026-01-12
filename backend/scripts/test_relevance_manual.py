#!/usr/bin/env python3
"""Manual test for proactive retrieval - quick check"""
import requests
import json

API_BASE = "http://localhost:8001/api"

def test_relevance():
    """Quick manual test"""
    print("🧪 Manual Relevance Test")
    print("="*60)
    
    # Test 1: Store a specific memory
    print("\n1. Storing test memory...")
    memory_text = "Machine learning models require learning rate 0.001 and batch size 32 for optimal performance."
    store_response = requests.post(
        f"{API_BASE}/memory/store",
        json={
            "conversation_id": "test-session",
            "turn_id": "test-1",
            "text": memory_text,
            "metadata": {"test": True}
        }
    )
    
    if store_response.status_code != 200:
        print(f"❌ Failed to store: {store_response.status_code}")
        return
    
    print(f"✅ Stored: {memory_text[:60]}...")
    
    # Test 2: Retrieve with related context
    print("\n2. Testing retrieval with RELATED context...")
    related_context = "I need to configure machine learning hyperparameters"
    
    retrieve_response = requests.post(
        f"{API_BASE}/proactive/retrieve",
        json={
            "context": related_context,
            "top_k": 5,
            "min_score": 0.3
        }
    )
    
    if retrieve_response.status_code != 200:
        print(f"❌ Failed to retrieve: {retrieve_response.status_code}")
        return
    
    result = retrieve_response.json()
    memories = result.get('memories', [])
    
    print(f"   Context: {related_context}")
    print(f"   Retrieved: {len(memories)} memories")
    
    found_ml_memory = False
    for mem in memories:
        if "machine learning" in mem['memory']['text'].lower() or "learning rate" in mem['memory']['text'].lower():
            found_ml_memory = True
            print(f"   ✅ Found ML memory! Relevance: {mem['relevance_score']:.2%}")
            break
    
    if not found_ml_memory:
        print(f"   ❌ ML memory NOT found in results!")
        print(f"   Retrieved memories:")
        for i, mem in enumerate(memories[:3], 1):
            print(f"      {i}. {mem['memory']['text'][:60]}... (relevance: {mem['relevance_score']:.2%})")
    
    # Test 3: Retrieve with UNRELATED context
    print("\n3. Testing retrieval with UNRELATED context...")
    unrelated_context = "The weather is nice today"
    
    retrieve_response2 = requests.post(
        f"{API_BASE}/proactive/retrieve",
        json={
            "context": unrelated_context,
            "top_k": 5,
            "min_score": 0.3
        }
    )
    
    if retrieve_response2.status_code == 200:
        result2 = retrieve_response2.json()
        memories2 = result2.get('memories', [])
        
        print(f"   Context: {unrelated_context}")
        print(f"   Retrieved: {len(memories2)} memories")
        
        found_ml_memory2 = False
        for mem in memories2:
            if "machine learning" in mem['memory']['text'].lower():
                found_ml_memory2 = True
                print(f"   ⚠️  ML memory found (shouldn't be!) Relevance: {mem['relevance_score']:.2%}")
                break
        
        if not found_ml_memory2:
            print(f"   ✅ ML memory correctly NOT retrieved for unrelated context")
    
    print("\n" + "="*60)
    print("Test complete!")

if __name__ == "__main__":
    test_relevance()







