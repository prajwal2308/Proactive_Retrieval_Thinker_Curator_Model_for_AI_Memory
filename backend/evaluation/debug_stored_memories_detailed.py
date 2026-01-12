"""Detailed debug of stored memories to see what's being stored and why"""

import asyncio
import httpx
import json

BASE_URL = "http://localhost:8000"
CONVERSATION_ID = "locomo_conv-26"

async def debug_memories():
    """Check what memories are stored"""
    print("🔍 Detailed Memory Analysis\n")
    print("="*80)
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Get all memories
        response = await client.get(
            f"{BASE_URL}/api/memory/all",
            params={"conversation_id": CONVERSATION_ID, "page_size": 100}
        )
        response.raise_for_status()
        result = response.json()
        memories = result.get("memories", [])
        
        print(f"Total memories stored: {len(memories)}\n")
        
        # Categorize by role
        user_memories = [m for m in memories if m.get("metadata", {}).get("role") == "user"]
        assistant_memories = [m for m in memories if m.get("metadata", {}).get("role") == "assistant"]
        
        print(f"📊 Breakdown:")
        print(f"   User messages: {len(user_memories)}")
        print(f"   AI responses: {len(assistant_memories)}")
        print()
        
        # Check for dia_id
        memories_with_dia_id = [m for m in memories if m.get("metadata", {}).get("dia_id")]
        print(f"   Memories with dia_id: {len(memories_with_dia_id)}")
        
        if memories_with_dia_id:
            print(f"\n✅ Memories WITH dia_id:")
            for m in memories_with_dia_id[:5]:
                dia_id = m.get("metadata", {}).get("dia_id")
                text = m.get("text", "")[:100]
                role = m.get("metadata", {}).get("role")
                decision = m.get("decision")
                print(f"   - dia_id: {dia_id}, role: {role}, decision: {decision}")
                print(f"     Text: {text}...")
        else:
            print(f"\n❌ NO memories have dia_id stored!")
        
        # Check for D1:3 specifically
        d1_3_memories = [m for m in memories if m.get("metadata", {}).get("dia_id") == "D1:3"]
        if d1_3_memories:
            print(f"\n✅ FOUND memory with dia_id 'D1:3':")
            for m in d1_3_memories:
                print(f"   Text: {m.get('text', '')}")
                print(f"   Role: {m.get('metadata', {}).get('role')}")
                print(f"   Decision: {m.get('decision')}")
        else:
            print(f"\n❌ Memory with dia_id 'D1:3' NOT FOUND")
            print(f"   This explains Recall@15 = 0%")
        
        # Show user messages
        if user_memories:
            print(f"\n📝 User Messages Stored ({len(user_memories)}):")
            for idx, m in enumerate(user_memories[:5], 1):
                text = m.get("text", "")[:150]
                dia_id = m.get("metadata", {}).get("dia_id", "None")
                decision = m.get("decision")
                print(f"   {idx}. dia_id={dia_id}, decision={decision}")
                print(f"      {text}...")
        else:
            print(f"\n❌ NO user messages stored!")
            print(f"   All user messages were discarded by Thinker-Curator")
            print(f"   This is why the answer is wrong - LLM has no user context")
        
        # Check if any memory mentions "LGBTQ" or "support group"
        lgbtq_memories = [m for m in memories if "lgbtq" in m.get("text", "").lower() or "support group" in m.get("text", "").lower()]
        print(f"\n🔍 Memories mentioning LGBTQ/support group: {len(lgbtq_memories)}")
        if lgbtq_memories:
            for m in lgbtq_memories[:3]:
                text = m.get("text", "")[:150]
                dia_id = m.get("metadata", {}).get("dia_id", "None")
                role = m.get("metadata", {}).get("role")
                print(f"   - dia_id={dia_id}, role={role}: {text}...")
        
        # Check for date mentions
        date_memories = [m for m in memories if any(word in m.get("text", "").lower() for word in ["may", "2023", "yesterday", "date"])]
        print(f"\n📅 Memories mentioning dates/time: {len(date_memories)}")
        if date_memories:
            for m in date_memories[:3]:
                text = m.get("text", "")[:150]
                dia_id = m.get("metadata", {}).get("dia_id", "None")
                print(f"   - dia_id={dia_id}: {text}...")
        else:
            print(f"   ❌ No memories contain date information")
            print(f"   This explains why answer doesn't have '7 May 2023'")

if __name__ == "__main__":
    asyncio.run(debug_memories())

