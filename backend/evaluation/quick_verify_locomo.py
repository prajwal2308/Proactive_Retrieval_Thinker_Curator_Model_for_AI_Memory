"""
Quick verification script to test if LoCoMo evaluation is working
Tests with 1 conversation, minimal turns/questions
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.locomo_evaluator import LoCoMoEvaluator

BASE_URL = "http://localhost:8000"
LOCOMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "locomo" / "data"

async def quick_verify():
    """Quick verification: 1 conversation, minimal processing"""
    print("\n" + "="*60)
    print("🔍 QUICK VERIFICATION: Testing LoCoMo Integration")
    print("="*60)
    
    evaluator = LoCoMoEvaluator(base_url=BASE_URL)
    
    # Load dataset
    print("\n📂 Loading LoCoMo dataset...")
    conversations = await evaluator.load_locomo_dataset(LOCOMO_DATA_PATH)
    
    if not conversations:
        print("❌ Failed to load LoCoMo dataset")
        return False
    
    print(f"✅ Loaded {len(conversations)} conversations")
    
    # Test with 1 conversation, ultra-fast mode
    print("\n⚡ Running ultra-fast test: 1 conversation, 15 turns, 10 questions")
    print("="*60)
    
    # Set ultra-fast mode
    evaluator._ultra_fast_mode = True
    
    # Override to use even fewer questions for quick test
    original_process = evaluator.process_conversation
    
    async def quick_process(conversation, conversation_id):
        result = await original_process(conversation, conversation_id)
        # Limit questions to 10 for quick test
        qa_results = result.get("qa_results", [])
        if len(qa_results) > 10:
            result["qa_results"] = qa_results[:10]
            print(f"   ⚡ Limited to first 10 questions for quick test")
        return result
    
    evaluator.process_conversation = quick_process
    
    try:
        results = await evaluator.run_evaluation(conversations, max_conversations=1, ultra_fast=True)
        
        if results and results.get("conversations"):
            conv_result = results["conversations"][0]
            print("\n" + "="*60)
            print("✅ VERIFICATION SUCCESSFUL!")
            print("="*60)
            print(f"Conversation: {conv_result.get('conversation_id')}")
            print(f"Turns processed: {conv_result.get('total_turns', 0)}")
            print(f"Questions evaluated: {len(conv_result.get('qa_results', []))}")
            print(f"Memories stored: {conv_result.get('memory_stats', {}).get('total_stored', 0)}")
            print(f"Memories retrieved: {conv_result.get('memory_stats', {}).get('total_retrieved', 0)}")
            
            qa_results = conv_result.get("qa_results", [])
            if qa_results:
                correct = sum(1 for qa in qa_results if qa.get("is_correct", False))
                print(f"Correct answers: {correct}/{len(qa_results)}")
                print(f"Accuracy: {correct/len(qa_results)*100:.1f}%")
            
            print("\n✅ Your application is working with LoCoMo!")
            print("="*60)
            return True
        else:
            print("❌ No results returned")
            return False
            
    except Exception as e:
        print(f"\n❌ ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(quick_verify())
    sys.exit(0 if success else 1)

