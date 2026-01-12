"""Check if memory with dia_id D1:3 is stored and has correct metadata"""

import asyncio
import httpx

BASE_URL = "http://localhost:8000"
CONVERSATION_ID = "locomo_conv-26"

async def check_memories():
    """Check stored memories for dia_id"""
    print("🔍 Checking stored memories for dia_id 'D1:3'...\n")
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        # Get all memories
        response = await client.get(
            f"{BASE_URL}/api/memory/all",
            params={"conversation_id": CONVERSATION_ID}
        )
        response.raise_for_status()
        result = response.json()
        memories = result.get("memories", []) if isinstance(result, dict) else result
        
        print(f"Total memories: {len(memories)}\n")
        
        found_d1_3 = False
        for idx, mem in enumerate(memories, 1):
            # Handle both dict and string formats
            if isinstance(mem, str):
                print(f"Memory {idx}: {mem[:100]}... (string format)")
                print()
                continue
            
            text = mem.get("text", "")
            metadata = mem.get("metadata", {})
            dia_id = metadata.get("dia_id") if isinstance(metadata, dict) else None
            
            print(f"Memory {idx}:")
            print(f"   Text: {text[:100]}...")
            print(f"   dia_id: {dia_id}")
            print(f"   Metadata: {metadata}")
            print()
            
            if dia_id == "D1:3":
                found_d1_3 = True
                print(f"   ✅ FOUND dia_id 'D1:3'!")
                print(f"   Full text: {text}")
        
        if not found_d1_3:
            print("❌ Memory with dia_id 'D1:3' NOT FOUND in stored memories")
            print("\nPossible reasons:")
            print("1. The turn wasn't processed (outside first 15 turns)")
            print("2. The memory was discarded by Thinker-Curator")
            print("3. dia_id wasn't stored in metadata (bug)")

if __name__ == "__main__":
    asyncio.run(check_memories())

