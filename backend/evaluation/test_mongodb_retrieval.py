"""Test MongoDB retrieval issue - why isn't MongoDB memory being retrieved?"""
import asyncio
import httpx
import json

async def test_mongodb_retrieval():
    client = httpx.AsyncClient(timeout=60.0)
    
    print("=" * 80)
    print("TESTING: 'what is my issue with mongodb?' retrieval")
    print("=" * 80)
    
    # Step 1: Check ALL stored memories (no conversation_id filter)
    print("\n1. Checking ALL stored memories in database...")
    response = await client.get(
        "http://localhost:8000/api/memory/all",
        params={"page": 1, "page_size": 200}  # No conversation_id - get all
    )
    all_memories = response.json().get("memories", [])
    print(f"   Found {len(all_memories)} total memories in database")
    
    # Filter for MongoDB-related memories
    mongodb_memories = []
    for mem in all_memories:
        text = mem.get('text', '').lower()
        if 'mongodb' in text or 'mongo' in text:
            mongodb_memories.append(mem)
            print(f"\n   🔍 MongoDB Memory Found:")
            print(f"      Text: {mem.get('text', '')[:100]}...")
            print(f"      Decision: {mem.get('decision', 'UNKNOWN')}")
            print(f"      Conversation ID: {mem.get('conversation_id', 'N/A')}")
            print(f"      Turn ID: {mem.get('turn_id', 'N/A')}")
            print(f"      Timestamp: {mem.get('timestamp', 'N/A')}")
    
    if not mongodb_memories:
        print("   ⚠️  No MongoDB-related memories found in database!")
    else:
        print(f"\n   ✅ Found {len(mongodb_memories)} MongoDB-related memories")
    
    # Step 2: Test retrieval WITHOUT conversation_id
    print("\n" + "=" * 80)
    print("2. Testing retrieval WITHOUT conversation_id (all conversations)...")
    print("=" * 80)
    
    retrieval_response = await client.post(
        "http://localhost:8000/api/proactive/retrieve",
        json={
            "context": "what is my issue with mongodb?",
            "conversation_id": None,  # No conversation_id - should search all
            "top_k": 10,
            "min_score": 0.3
        }
    )
    
    if retrieval_response.status_code != 200:
        print(f"   ❌ Error: {retrieval_response.status_code}")
        print(f"   Response: {retrieval_response.text}")
        await client.aclose()
        return
    
    retrieval_data = retrieval_response.json()
    retrieved_memories = retrieval_data.get('memories', [])
    total_available = retrieval_data.get('total_available', 0)
    
    print(f"\n   Total available memories: {total_available}")
    print(f"   Retrieved memories: {len(retrieved_memories)}")
    
    if retrieved_memories:
        print("\n   📋 Retrieved Memories (Top 10):")
        for i, mem_data in enumerate(retrieved_memories[:10], 1):
            memory = mem_data.get('memory', {})
            text = memory.get('text', '')
            score = mem_data.get('relevance_score', 0)
            thinker_score = mem_data.get('thinker_relevance', 0)
            curator_score = mem_data.get('curator_relevance', 0)
            
            print(f"\n   {i}. Score: {score:.3f} (Thinker: {thinker_score:.3f}, Curator: {curator_score:.3f})")
            print(f"      Text: {text[:120]}...")
            print(f"      Decision: {memory.get('decision', 'N/A')}")
            print(f"      Conv ID: {memory.get('conversation_id', 'N/A')}")
            
            # Check if this is a MongoDB memory
            if 'mongodb' in text.lower() or 'mongo' in text.lower():
                print(f"      ✅ THIS IS A MONGODB MEMORY!")
    else:
        print("   ❌ No memories retrieved!")
    
    # Step 3: Check if MongoDB memories are being filtered out
    print("\n" + "=" * 80)
    print("3. Checking if MongoDB memories are STORE/SUMMARIZE (not DISCARD)...")
    print("=" * 80)
    
    for mem in mongodb_memories:
        decision = mem.get('decision', '')
        print(f"   Memory: {mem.get('text', '')[:60]}...")
        print(f"   Decision: {decision}")
        if decision == 'discard':
            print(f"   ⚠️  This MongoDB memory is DISCARDED - won't be retrieved!")
        else:
            print(f"   ✅ This MongoDB memory should be retrievable")
    
    # Step 4: Test with a specific conversation_id if we found MongoDB memories
    if mongodb_memories:
        test_conv_id = mongodb_memories[0].get('conversation_id')
        print("\n" + "=" * 80)
        print(f"4. Testing retrieval WITH conversation_id: {test_conv_id}")
        print("=" * 80)
        
        retrieval_response2 = await client.post(
            "http://localhost:8000/api/proactive/retrieve",
            json={
                "context": "what is my issue with mongodb?",
                "conversation_id": test_conv_id,
                "top_k": 10,
                "min_score": 0.3
            }
        )
        
        if retrieval_response2.status_code == 200:
            retrieval_data2 = retrieval_response2.json()
            retrieved_memories2 = retrieval_data2.get('memories', [])
            print(f"\n   Retrieved memories: {len(retrieved_memories2)}")
            
            for i, mem_data in enumerate(retrieved_memories2[:5], 1):
                memory = mem_data.get('memory', {})
                text = memory.get('text', '')
                score = mem_data.get('relevance_score', 0)
                print(f"   {i}. Score: {score:.3f} - {text[:80]}...")
                if 'mongodb' in text.lower():
                    print(f"      ✅ MONGODB MEMORY FOUND!")
    
    await client.aclose()
    print("\n" + "=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    asyncio.run(test_mongodb_retrieval())
