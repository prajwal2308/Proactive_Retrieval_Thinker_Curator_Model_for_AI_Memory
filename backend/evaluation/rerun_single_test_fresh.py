"""
Rerun single question test with fresh memory storage (using fixed code)
Clears existing memories and re-processes conversation with dia_id support
"""

import asyncio
import json
import httpx
from pathlib import Path
from typing import Dict, Any, List

BASE_URL = "http://localhost:8000"
LOCOMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "locomo" / "data"

async def load_locomo_dataset(data_path: Path) -> List[Dict[str, Any]]:
    """Load LoCoMo dataset"""
    data_file = data_path / "locomo10.json"
    if not data_file.exists():
        print(f"❌ LoCoMo data file not found: {data_file}")
        return []
    
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    return data if isinstance(data, list) else []

async def clear_conversation_memories(conversation_id: str):
    """Clear all memories for a conversation"""
    print(f"\n🗑️  Clearing existing memories for {conversation_id}...")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Get all memories
            response = await client.get(
                f"{BASE_URL}/api/memory/all",
                params={"conversation_id": conversation_id}
            )
            response.raise_for_status()
            memories = response.json()
            
            print(f"   Found {len(memories)} existing memories")
            
            # Delete each memory
            deleted = 0
            for mem in memories:
                memory_id = mem.get("memory_id")
                if memory_id:
                    try:
                        delete_response = await client.delete(f"{BASE_URL}/api/memory/{memory_id}")
                        if delete_response.status_code == 200:
                            deleted += 1
                    except:
                        pass
            
            print(f"   ✅ Deleted {deleted} memories")
            return deleted
    except Exception as e:
        print(f"   ⚠️  Error clearing memories: {e}")
        return 0

async def process_conversation_turns(conversation_id: str, turns: List[Dict], max_turns: int = 15):
    """Process conversation turns and store memories with dia_id"""
    print(f"\n📝 Processing {min(len(turns), max_turns)} turns to store memories...")
    
    processed = 0
    stored = 0
    
    for turn in turns[:max_turns]:
        user_message = turn.get("user", "")
        dia_id = turn.get("dia_id", "")
        
        if not user_message:
            continue
        
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{BASE_URL}/api/llm-proxy/chat-and-store",
                    json={
                        "user_message": user_message,
                        "conversation_id": conversation_id,
                        "context_conversation_ids": [conversation_id],
                        "top_k_memories": 15,
                        "min_relevance_score": 0.3,
                        "include_salience_analysis": True,
                        "llm_provider": "mistral",
                        "llm_model": "mistral-small-latest",
                        "dia_id": dia_id if dia_id else None  # ✅ Now passing dia_id
                    }
                )
                response.raise_for_status()
                result = response.json()
                
                # Check if stored
                salience = result.get("salience_analysis", {})
                if salience and salience.get("decision") == "store":
                    stored += 1
                
                processed += 1
                if processed % 5 == 0:
                    print(f"   Processed {processed}/{min(len(turns), max_turns)} turns, stored {stored} memories")
        except Exception as e:
            print(f"   ⚠️  Error processing turn: {e}")
            continue
    
    print(f"   ✅ Processed {processed} turns, stored {stored} memories")
    return stored

async def test_question(conversation_id: str, question: str, ground_truth: Dict[str, Any]):
    """Test a question after fresh memory storage"""
    print(f"\n🔍 Testing question: {question}")
    
    # Get answer
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{BASE_URL}/api/llm-proxy/chat",
                json={
                    "user_message": question,
                    "conversation_id": conversation_id,
                    "context_conversation_ids": [conversation_id],
                    "top_k_memories": 15,
                    "min_relevance_score": 0.3,
                    "llm_provider": "mistral",
                    "llm_model": "mistral-small-latest"
                }
            )
            response.raise_for_status()
            result = response.json()
            
            answer = result.get("llm_response", "")
            retrieved = result.get("retrieved_memories", [])
            
            print(f"\n📊 Results:")
            print(f"   Answer: {answer[:200]}...")
            print(f"   Retrieved memories: {len(retrieved)}")
            
            # Check token usage
            api_response = result.get("api_response", {})
            if api_response:
                response_data = api_response.get("response", {})
                if isinstance(response_data, dict):
                    usage = response_data.get("usage", {})
                    if usage:
                        print(f"   ✅ Token Usage:")
                        print(f"      Input: {usage.get('prompt_tokens', 0)}")
                        print(f"      Output: {usage.get('completion_tokens', 0)}")
                        print(f"      Total: {usage.get('total_tokens', 0)}")
                    else:
                        print(f"   ⚠️  No usage in response")
                        print(f"   Response keys: {list(response_data.keys())[:10]}")
            
            # Check Recall@15
            ground_truth_evidence = ground_truth.get("evidence", [])
            if ground_truth_evidence:
                print(f"\n📊 Recall@15 Analysis:")
                print(f"   Ground truth evidence (dia_ids): {ground_truth_evidence}")
                
                found_evidence = []
                for mem in retrieved[:15]:
                    # Handle API response format: mem is a dict with keys like "memory_id", "text", "relevance_score", etc.
                    # The metadata is directly in mem, not nested
                    if isinstance(mem, dict):
                        # API returns: {"memory_id": ..., "text": ..., "relevance_score": ..., "decision": ..., "timestamp": ...}
                        # metadata might be in mem directly or we need to check the structure
                        metadata = mem.get("metadata", {})
                        if not metadata and "memory_id" in mem:
                            # Try to get from memory_id pattern or check if dia_id is at top level
                            dia_id = mem.get("dia_id")  # Check top level first
                            if not dia_id:
                                # Check metadata dict
                                if isinstance(metadata, dict):
                                    dia_id = metadata.get("dia_id")
                        else:
                            dia_id = metadata.get("dia_id") if isinstance(metadata, dict) else None
                    else:
                        dia_id = None
                    
                    # Also check if dia_id is at top level of mem
                    if not dia_id and isinstance(mem, dict):
                        dia_id = mem.get("dia_id")
                    
                    if dia_id and str(dia_id) in [str(e) for e in ground_truth_evidence]:
                        found_evidence.append(dia_id)
                        text = mem.get("text", "")[:100] if isinstance(mem, dict) else str(mem)[:100]
                        print(f"   ✅ Found evidence dia_id {dia_id}: {text}...")
                
                if found_evidence:
                    recall = len(found_evidence) / len(ground_truth_evidence)
                    print(f"   ✅ Recall@15: {recall*100:.1f}% ({len(found_evidence)}/{len(ground_truth_evidence)} found)")
                else:
                    print(f"   ❌ Recall@15: 0% (no evidence found)")
            
            # Check answer correctness
            ground_truth_answer = ground_truth.get("answer", "")
            if answer and ground_truth_answer:
                answer_lower = answer.lower()
                gt_lower = ground_truth_answer.lower()
                gt_terms = set(gt_lower.split())
                gt_terms = {t for t in gt_terms if len(t) > 3}
                answer_terms = set(answer_lower.split())
                overlap = len(gt_terms & answer_terms)
                
                if overlap / len(gt_terms) > 0.5 if gt_terms else False:
                    print(f"\n✅ Answer appears CORRECT (overlap: {overlap}/{len(gt_terms)} terms)")
                else:
                    print(f"\n❌ Answer appears INCORRECT (overlap: {overlap}/{len(gt_terms)} terms)")
                    print(f"   Expected: {ground_truth_answer}")
                    print(f"   Got: {answer[:150]}...")
            
    except Exception as e:
        print(f"   ❌ Error: {e}")
        import traceback
        traceback.print_exc()

async def main():
    """Main function"""
    print("="*80)
    print("🔄 RERUNNING SINGLE TEST WITH FRESH MEMORIES")
    print("="*80)
    
    # Load dataset
    print("\n📂 Loading LoCoMo dataset...")
    conversations = await load_locomo_dataset(LOCOMO_DATA_PATH)
    
    if not conversations:
        print("❌ Failed to load dataset")
        return
    
    # Get first conversation
    conversation = conversations[0]
    conversation_id = f"locomo_{conversation.get('sample_id', 'conv-26')}"
    
    # Extract turns
    conv_data = conversation.get("conversation", {})
    turns = []
    session_keys = sorted([k for k in conv_data.keys() 
                          if k.startswith("session_") and 
                          not k.endswith("_date_time") and 
                          not k.endswith("_summary") and
                          not k.endswith("_observation")],
                         key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0)
    
    for session_key in session_keys:
        session_turns = conv_data.get(session_key, [])
        if isinstance(session_turns, list):
            for turn in session_turns:
                if isinstance(turn, dict) and "text" in turn:
                    turn_text = turn.get("text", "")
                    speaker = turn.get("speaker", "")
                    dia_id = turn.get("dia_id", "")
                    
                    if speaker and turn_text:
                        user_message = f"{speaker}: {turn_text}"
                    else:
                        user_message = turn_text
                    
                    turns.append({
                        "user": user_message,
                        "speaker": speaker,
                        "dia_id": dia_id,
                        "session": session_key
                    })
    
    # Get first question
    qa_items = conversation.get("qa", [])
    if not qa_items:
        print("❌ No QA items")
        return
    
    first_qa = qa_items[0]
    question = first_qa.get("question", "")
    ground_truth = {
        "answer": first_qa.get("answer", ""),
        "evidence": first_qa.get("evidence", [])
    }
    
    print(f"\n📋 Question: {question}")
    print(f"   Expected answer: {ground_truth['answer']}")
    print(f"   Evidence dia_ids: {ground_truth['evidence']}")
    
    # Step 1: Clear existing memories
    await clear_conversation_memories(conversation_id)
    
    # Step 2: Process turns with dia_id support (first 15 turns)
    await process_conversation_turns(conversation_id, turns, max_turns=15)
    
    # Step 3: Test the question
    await test_question(conversation_id, question, ground_truth)
    
    print("\n" + "="*80)
    print("✅ Test Complete")
    print("="*80)

if __name__ == "__main__":
    asyncio.run(main())

