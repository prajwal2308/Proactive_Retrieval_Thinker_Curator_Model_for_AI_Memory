"""
Debug script to trace through a single LoCoMo question
Shows what memories are retrieved, what answer is generated, and why it might be wrong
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

async def debug_question(conversation_id: str, question: str, ground_truth: Dict[str, Any]):
    """Debug a single question end-to-end"""
    
    print("\n" + "="*80)
    print(f"🔍 DEBUGGING QUESTION")
    print("="*80)
    print(f"Conversation ID: {conversation_id}")
    print(f"Question: {question}")
    print(f"Ground Truth Answer: {ground_truth.get('answer', 'N/A')}")
    print(f"Ground Truth Evidence (dia_ids): {ground_truth.get('evidence', [])}")
    print("="*80)
    
    # Step 1: Check what memories exist for this conversation
    print("\n📂 Step 1: Checking stored memories...")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{BASE_URL}/api/memory/all",
                params={"conversation_id": conversation_id}
            )
            response.raise_for_status()
            all_memories = response.json()
            
            print(f"   Total memories in conversation: {len(all_memories)}")
            if all_memories:
                print(f"   Sample memory:")
                sample = all_memories[0]
                print(f"     - Text: {sample.get('text', '')[:200]}...")
                print(f"     - Decision: {sample.get('decision', 'N/A')}")
                print(f"     - Turn ID: {sample.get('turn_id', 'N/A')}")
    except Exception as e:
        print(f"   ❌ Error fetching memories: {e}")
        all_memories = []
    
    # Step 2: Call proactive retrieval to see what gets retrieved
    print("\n🔍 Step 2: Testing proactive retrieval...")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{BASE_URL}/api/proactive/retrieve",
                json={
                    "context": question,
                    "conversation_id": conversation_id,
                    "context_conversation_ids": [conversation_id],
                    "top_k": 15,
                    "min_relevance_score": 0.3
                }
            )
            response.raise_for_status()
            retrieval_result = response.json()
            
            retrieved_memories = retrieval_result.get("memories", [])
            print(f"   Retrieved {len(retrieved_memories)} memories")
            
            if retrieved_memories:
                print(f"\n   Top 5 Retrieved Memories:")
                for idx, mem in enumerate(retrieved_memories[:5], 1):
                    memory_obj = mem.get("memory", {}) if isinstance(mem.get("memory"), dict) else mem
                    text = memory_obj.get("text", str(memory_obj))[:150]
                    score = mem.get("relevance_score", 0)
                    print(f"   {idx}. Score: {score:.3f}")
                    print(f"      Text: {text}...")
            else:
                print("   ⚠️  NO MEMORIES RETRIEVED!")
                
    except Exception as e:
        print(f"   ❌ Error in retrieval: {e}")
        import traceback
        traceback.print_exc()
        retrieved_memories = []
    
    # Step 3: Call LLM proxy to get answer
    print("\n🤖 Step 3: Getting LLM answer...")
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
            enriched_context = result.get("enriched_context", "")
            
            print(f"   Answer: {answer[:300]}...")
            print(f"   Retrieved memories count: {len(retrieved)}")
            print(f"   Enriched context length: {len(enriched_context)} chars")
            
            # Check token usage
            api_response = result.get("api_response", {})
            print(f"\n   Token Usage:")
            if api_response:
                if isinstance(api_response, dict):
                    usage = api_response.get("usage", {})
                    if usage:
                        print(f"     Input tokens: {usage.get('prompt_tokens', 0)}")
                        print(f"     Output tokens: {usage.get('completion_tokens', 0)}")
                        print(f"     Total tokens: {usage.get('total_tokens', 0)}")
                    else:
                        print(f"     ⚠️  No usage info in api_response")
                        print(f"     api_response keys: {list(api_response.keys())}")
                else:
                    print(f"     ⚠️  api_response is not a dict: {type(api_response)}")
            else:
                print(f"     ⚠️  No api_response in result")
            
            # Show retrieved memories
            if retrieved:
                print(f"\n   Memories used in context:")
                for idx, mem in enumerate(retrieved[:5], 1):
                    text = mem.get("text", "")[:150]
                    score = mem.get("relevance_score", 0)
                    print(f"   {idx}. Score: {score:.3f} - {text}...")
            
    except Exception as e:
        print(f"   ❌ Error getting answer: {e}")
        import traceback
        traceback.print_exc()
        answer = ""
    
    # Step 4: Check Recall@15 calculation
    print("\n📊 Step 4: Analyzing Recall@15...")
    ground_truth_evidence = ground_truth.get("evidence", [])
    if ground_truth_evidence:
        print(f"   Ground truth evidence (dia_ids): {ground_truth_evidence}")
        
        # Check if any retrieved memories have matching dia_ids
        found_evidence = []
        for mem in retrieved_memories[:15]:  # Top 15
            memory_obj = mem.get("memory", {}) if isinstance(mem.get("memory"), dict) else mem
            metadata = memory_obj.get("metadata", {}) if isinstance(memory_obj, dict) else {}
            dia_id = metadata.get("dia_id") if isinstance(metadata, dict) else None
            
            if dia_id and str(dia_id) in [str(e) for e in ground_truth_evidence]:
                found_evidence.append(dia_id)
                text = memory_obj.get("text", str(memory_obj))[:100]
                print(f"   ✅ Found evidence dia_id {dia_id}: {text}...")
        
        if not found_evidence:
            print(f"   ❌ NO GROUND TRUTH EVIDENCE FOUND in top 15 retrieved memories")
            print(f"   This explains Recall@15 = 0%")
    else:
        print(f"   ⚠️  No ground truth evidence provided")
    
    # Step 5: Check answer correctness
    print("\n✅ Step 5: Checking answer correctness...")
    ground_truth_answer = ground_truth.get("answer", "")
    if answer and ground_truth_answer:
        answer_lower = answer.lower()
        gt_lower = ground_truth_answer.lower()
        
        # Simple key term matching
        gt_terms = set(gt_lower.split())
        gt_terms = {t for t in gt_terms if len(t) > 3}
        answer_terms = set(answer_lower.split())
        overlap = len(gt_terms & answer_terms)
        
        print(f"   Ground truth key terms: {list(gt_terms)[:10]}")
        print(f"   Answer key terms: {list(answer_terms)[:10]}")
        print(f"   Overlap: {overlap}/{len(gt_terms)} terms")
        print(f"   Match ratio: {overlap/len(gt_terms)*100:.1f}%" if gt_terms else "N/A")
        
        if overlap / len(gt_terms) > 0.5 if gt_terms else False:
            print(f"   ✅ Answer appears correct")
        else:
            print(f"   ❌ Answer appears incorrect")
    
    print("\n" + "="*80)

async def main():
    """Main function"""
    # Load dataset
    print("Loading LoCoMo dataset...")
    conversations = await load_locomo_dataset(LOCOMO_DATA_PATH)
    
    if not conversations:
        print("❌ Failed to load dataset")
        return
    
    # Get first conversation and first question
    conversation = conversations[0]
    conversation_id = f"locomo_{conversation.get('sample_id', 'conv-26')}"
    
    qa_items = conversation.get("qa", [])
    if not qa_items:
        print("❌ No QA items in conversation")
        return
    
    # Get first question
    first_qa = qa_items[0]
    question = first_qa.get("question", "")
    ground_truth = {
        "answer": first_qa.get("answer", ""),
        "evidence": first_qa.get("evidence", [])
    }
    
    print(f"\n📋 Using first question from conversation {conversation_id}")
    print(f"Question: {question}")
    
    # Debug the question
    await debug_question(conversation_id, question, ground_truth)

if __name__ == "__main__":
    asyncio.run(main())

