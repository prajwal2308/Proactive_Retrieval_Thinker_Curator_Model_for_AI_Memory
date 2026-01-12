"""Debug why D1:3 memory is not being retrieved"""

import asyncio
import httpx

BASE_URL = "http://localhost:8000"
CONVERSATION_ID = "locomo_conv-26"
QUESTION = "When did Caroline go to the LGBTQ support group?"

async def debug_retrieval():
    """Debug retrieval for the question"""
    print("🔍 Debugging Retrieval for D1:3\n")
    print("="*80)
    print(f"Question: {QUESTION}")
    print(f"Conversation ID: {CONVERSATION_ID}")
    print("="*80)
    
    # Step 1: Check if D1:3 is stored
    print("\n📂 Step 1: Checking if D1:3 is stored...")
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(
            f"{BASE_URL}/api/memory/all",
            params={"conversation_id": CONVERSATION_ID, "page_size": 50}
        )
        response.raise_for_status()
        result = response.json()
        memories = result.get("memories", [])
        
        d1_3_memories = [m for m in memories if m.get("metadata", {}).get("dia_id") == "D1:3"]
        if d1_3_memories:
            d1_3 = d1_3_memories[0]
            print(f"   ✅ D1:3 is stored!")
            print(f"   Text: {d1_3.get('text', '')[:150]}...")
            print(f"   Decision: {d1_3.get('decision')}")
            print(f"   Final Score: {d1_3.get('final_score', 0):.3f}")
        else:
            print(f"   ❌ D1:3 NOT found in stored memories")
            return
    
    # Step 2: Test proactive retrieval
    print("\n🔍 Step 2: Testing proactive retrieval...")
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{BASE_URL}/api/proactive/retrieve",
            json={
                "context": QUESTION,
                "conversation_id": CONVERSATION_ID,
                "context_conversation_ids": [CONVERSATION_ID],
                "top_k": 15,
                "min_relevance_score": 0.3
            }
        )
        response.raise_for_status()
        result = response.json()
        
        retrieved = result.get("memories", [])
        print(f"   Retrieved {len(retrieved)} memories")
        
        # Check if D1:3 is in retrieved
        d1_3_found = False
        d1_3_position = None
        print(f"\n   Top 15 Retrieved Memories:")
        for idx, mem in enumerate(retrieved[:15], 1):
            memory_obj = mem.get("memory", {}) if isinstance(mem.get("memory"), dict) else mem
            text = memory_obj.get("text", str(memory_obj))[:80]
            score = mem.get("relevance_score", 0)
            dia_id = memory_obj.get("metadata", {}).get("dia_id") if isinstance(memory_obj, dict) else None
            
            marker = " ⭐ D1:3" if dia_id == "D1:3" else ""
            print(f"   {idx}. Score: {score:.3f}, dia_id: {dia_id}{marker}")
            print(f"      {text}...")
            
            if dia_id == "D1:3":
                d1_3_found = True
                d1_3_position = idx
                d1_3_score = score
        
        if d1_3_found:
            print(f"\n   ✅ D1:3 FOUND at position {d1_3_position} with score {d1_3_score:.3f}")
        else:
            print(f"\n   ❌ D1:3 NOT in top 15 retrieved memories")
            print(f"   This explains Recall@15 = 0%")
            
            # Check what scores the retrieved memories have
            print(f"\n   Score range of retrieved memories:")
            scores = [m.get("relevance_score", 0) for m in retrieved[:15]]
            if scores:
                print(f"      Min: {min(scores):.3f}")
                print(f"      Max: {max(scores):.3f}")
                print(f"      Avg: {sum(scores)/len(scores):.3f}")
    
    # Step 3: Check what text D1:3 contains
    print("\n📝 Step 3: Analyzing D1:3 memory content...")
    d1_3_text = d1_3.get("text", "")
    question_lower = QUESTION.lower()
    d1_3_lower = d1_3_text.lower()
    
    print(f"   Question keywords: {set(question_lower.split())}")
    print(f"   D1:3 text: {d1_3_text}")
    print(f"   Contains 'lgbtq': {'lgbtq' in d1_3_lower}")
    print(f"   Contains 'support group': {'support group' in d1_3_lower}")
    print(f"   Contains 'went': {'went' in d1_3_lower}")
    print(f"   Contains 'when': {'when' in question_lower}")
    print(f"   Contains 'date/time words': {any(w in d1_3_lower for w in ['yesterday', 'today', 'may', '2023'])}")
    
    print("\n" + "="*80)

if __name__ == "__main__":
    asyncio.run(debug_retrieval())
