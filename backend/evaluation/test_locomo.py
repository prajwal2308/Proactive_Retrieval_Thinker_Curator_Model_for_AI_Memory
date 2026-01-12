"""Quick test script for LoCoMo evaluation"""
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.locomo_evaluator import LoCoMoEvaluator, LOCOMO_DATA_PATH

async def test_load():
    """Test loading the LoCoMo dataset"""
    print(f"Testing LoCoMo dataset loading...")
    print(f"Data path: {LOCOMO_DATA_PATH}")
    print(f"Path exists: {LOCOMO_DATA_PATH.exists()}")
    
    evaluator = LoCoMoEvaluator()
    conversations = await evaluator.load_locomo_dataset(LOCOMO_DATA_PATH)
    
    print(f"\nLoaded {len(conversations)} conversations")
    
    if conversations:
        sample = conversations[0]
        print(f"\nSample conversation keys: {list(sample.keys())}")
        print(f"Has QA: {len(sample.get('qa', []))} questions")
        
        conv = sample.get('conversation', {})
        sessions = [k for k in conv.keys() if k.startswith('session_') and not any(k.endswith(x) for x in ['_date_time', '_summary', '_observation'])]
        print(f"Sessions: {len(sessions)}")
        print(f"First 3 sessions: {sessions[:3]}")
        
        # Check first session
        if sessions:
            first_session = conv.get(sessions[0], [])
            print(f"\nFirst session has {len(first_session)} turns")
            if first_session:
                print(f"First turn: {first_session[0]}")
    
    return conversations

if __name__ == "__main__":
    conversations = asyncio.run(test_load())
    print(f"\n✅ Dataset loading test complete!")
