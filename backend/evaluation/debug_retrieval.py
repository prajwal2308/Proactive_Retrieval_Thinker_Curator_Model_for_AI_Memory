"""Debug script to test memory retrieval"""
import asyncio
import httpx
import json

async def test_retrieval():
    client = httpx.AsyncClient(timeout=60.0)
    conversation_id = "test_conv_1765528217"  # From test results
    
    # First, check what memories exist
    print("1. Checking stored memories...")
    response = await client.get(
        "http://localhost:8000/api/memory/all",
        params={"conversation_id": conversation_id, "page": 1, "page_size": 100}
    )
    memories = response.json().get("memories", [])
    print(f"   Found {len(memories)} stored memories:")
    for i, mem in enumerate(memories[:5], 1):
        print(f"   {i}. {mem.get('text', '')[:80]}...")
        print(f"      Decision: {mem.get('decision', 'UNKNOWN')}")
    
    # Test retrieval for "Earlier you mentioned Zustand"
    print("\n2. Testing retrieval for 'Earlier you mentioned Zustand...'")
    retrieval_response = await client.post(
        "http://localhost:8000/api/proactive/retrieve",
        json={
            "context": "Earlier you mentioned Zustand. I'm having trouble with the store not updating. Can you help?",
            "conversation_id": conversation_id,
            "top_k": 5,
            "min_score": 0.3
        }
    )
    retrieval_data = retrieval_response.json()
    print(f"   Retrieved: {retrieval_data.get('retrieved_count', 0)} memories")
    for i, mem in enumerate(retrieval_data.get('memories', [])[:3], 1):
        print(f"   {i}. {mem.get('memory', {}).get('text', '')[:80]}...")
        print(f"      Relevance: {mem.get('relevance_score', 0):.3f}")
    
    # Test retrieval for "what is issue with my mongodb"
    print("\n3. Testing retrieval for 'what is issue with my mongodb'")
    retrieval_response2 = await client.post(
        "http://localhost:8000/api/proactive/retrieve",
        json={
            "context": "what is issue with my mongodb",
            "conversation_id": conversation_id,
            "top_k": 5,
            "min_score": 0.3
        }
    )
    retrieval_data2 = retrieval_response2.json()
    print(f"   Retrieved: {retrieval_data2.get('retrieved_count', 0)} memories")
    for i, mem in enumerate(retrieval_data2.get('memories', [])[:3], 1):
        print(f"   {i}. {mem.get('memory', {}).get('text', '')[:80]}...")
        print(f"      Relevance: {mem.get('relevance_score', 0):.3f}")
    
    await client.aclose()

if __name__ == "__main__":
    asyncio.run(test_retrieval())




