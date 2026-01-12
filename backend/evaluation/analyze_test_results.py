"""Analyze test results and identify issues"""
import asyncio
import httpx
import json

async def analyze():
    client = httpx.AsyncClient(timeout=60.0)
    conversation_id = "test_conv_1765528217"
    
    # Get all memories
    response = await client.get(
        "http://localhost:8000/api/memory/all",
        params={"conversation_id": conversation_id, "page": 1, "page_size": 100}
    )
    memories = response.json().get("memories", [])
    
    print("="*80)
    print("STORED MEMORIES ANALYSIS")
    print("="*80)
    print(f"\nTotal memories stored: {len(memories)}\n")
    
    for i, mem in enumerate(memories, 1):
        text = mem.get('text', '')
        decision = mem.get('decision', 'UNKNOWN')
        role = mem.get('metadata', {}).get('role', 'unknown')
        
        print(f"{i}. Decision: {decision}, Role: {role}")
        print(f"   Text: {text[:100]}...")
        print()
    
    # Test specific queries
    print("\n" + "="*80)
    print("RETRIEVAL TEST ANALYSIS")
    print("="*80)
    
    test_cases = [
        ("Earlier you mentioned Zustand. I'm having trouble with the store not updating.", "Should find Zustand memory"),
        ("what is issue with my mongodb", "Should find MongoDB connection string memory")
    ]
    
    for query, expected in test_cases:
        print(f"\nQuery: '{query}'")
        print(f"Expected: {expected}")
        
        # Call retrieval API
        retrieval_response = await client.post(
            "http://localhost:8000/api/proactive/retrieve",
            json={
                "context": query,
                "conversation_id": conversation_id,
                "top_k": 10,
                "min_score": 0.1  # Very low threshold
            }
        )
        
        if retrieval_response.status_code != 200:
            print(f"   ❌ API Error: {retrieval_response.status_code}")
            print(f"   Response: {retrieval_response.text[:200]}")
            continue
        
        retrieval_data = retrieval_response.json()
        retrieved = retrieval_data.get('memories', [])
        
        print(f"   Retrieved: {len(retrieved)} memories")
        print(f"   Total available: {retrieval_data.get('total_available', 0)}")
        
        if retrieved:
            for j, mem in enumerate(retrieved[:3], 1):
                mem_text = mem.get('memory', {}).get('text', '')
                score = mem.get('relevance_score', 0)
                print(f"   {j}. Score: {score:.3f} - {mem_text[:70]}...")
        else:
            print("   ❌ NO MEMORIES RETRIEVED")
            print("   This is the problem!")
    
    await client.aclose()

if __name__ == "__main__":
    asyncio.run(analyze())




