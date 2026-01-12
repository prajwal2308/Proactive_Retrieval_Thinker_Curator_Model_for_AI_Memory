"""Direct test of proactive retrieval to see what's happening"""
import asyncio
import sys
sys.path.insert(0, '/Users/prajwal.srinivas238/ML_FinalProject/ML-Project--CS535/backend')

from app.database.mongo import MongoDB
from app.routers.proactive_retrieval import proactive_retrieve, ProactiveRetrievalRequest

async def test():
    db = MongoDB()
    await db.connect()
    
    conversation_id = "test_conv_1765528217"
    
    # Get memories directly
    memories, total = await db.get_memories(
        page=1,
        page_size=100,
        conversation_id=conversation_id
    )
    print(f"Found {len(memories)} memories in database")
    for i, mem in enumerate(memories[:3], 1):
        print(f"{i}. {mem.get('text', '')[:60]}...")
        print(f"   Decision: {mem.get('decision', 'UNKNOWN')}")
    
    # Test retrieval
    print("\n" + "="*80)
    print("Testing retrieval: 'what is issue with my mongodb'")
    print("="*80)
    
    request = ProactiveRetrievalRequest(
        context="what is issue with my mongodb",
        conversation_id=conversation_id,
        top_k=5,
        min_score=0.1  # Very low threshold
    )
    
    try:
        response = await proactive_retrieve(request, db)
        print(f"\nRetrieved: {response.retrieved_count} memories")
        print(f"Total available: {response.total_available}")
        
        if response.memories:
            for i, mem in enumerate(response.memories, 1):
                print(f"\n{i}. Relevance: {mem.relevance_score:.3f}")
                print(f"   Text: {mem.memory.text[:80]}...")
        else:
            print("\n❌ No memories retrieved!")
            print("This suggests a bug in the retrieval logic.")
    except Exception as e:
        print(f"\n❌ Error during retrieval: {e}")
        import traceback
        traceback.print_exc()
    
    await db.close()

if __name__ == "__main__":
    asyncio.run(test())




