"""Debug relevance scoring"""
import asyncio
import httpx
import json

async def test_relevance():
    client = httpx.AsyncClient(timeout=60.0)
    conversation_id = "test_conv_1765528217"
    
    # Get stored memories
    response = await client.get(
        "http://localhost:8000/api/memory/all",
        params={"conversation_id": conversation_id, "page": 1, "page_size": 100}
    )
    memories = response.json().get("memories", [])
    
    print(f"Found {len(memories)} memories\n")
    
    # Test queries
    test_queries = [
        ("Earlier you mentioned Zustand. I'm having trouble with the store not updating.", "zustand"),
        ("what is issue with my mongodb", "mongodb")
    ]
    
    for query, expected_term in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"Expected to find: {expected_term}")
        print(f"{'='*80}\n")
        
        # Test with different min_score thresholds
        for min_score in [0.1, 0.2, 0.3, 0.4, 0.5]:
            retrieval_response = await client.post(
                "http://localhost:8000/api/proactive/retrieve",
                json={
                    "context": query,
                    "conversation_id": conversation_id,
                    "top_k": 10,
                    "min_score": min_score
                }
            )
            retrieval_data = retrieval_response.json()
            retrieved = retrieval_data.get('memories', [])
            
            print(f"  min_score={min_score}: {len(retrieved)} memories retrieved")
            if retrieved:
                for i, mem in enumerate(retrieved[:3], 1):
                    text = mem.get('memory', {}).get('text', '')[:60]
                    score = mem.get('relevance_score', 0)
                    print(f"    {i}. Score: {score:.3f} - {text}...")
            print()
    
    await client.aclose()

if __name__ == "__main__":
    asyncio.run(test_relevance())




