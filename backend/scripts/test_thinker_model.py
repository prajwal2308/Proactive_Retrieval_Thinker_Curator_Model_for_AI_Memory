#!/usr/bin/env python3
"""Quick test script to verify Thinker (DeBERTa) model is working"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from app.agents.thinker import ThinkerAgent
from app.config import TRANSFORMER_MODELS

def test_thinker_model():
    """Test if Thinker model loads and works correctly"""
    
    print("=" * 60)
    print("🧪 Testing Thinker (DeBERTa) Model")
    print("=" * 60)
    
    # Check if model path exists
    deberta_path = TRANSFORMER_MODELS.get('deberta')
    print(f"\n1️⃣  Checking model path...")
    print(f"   Path: {deberta_path}")
    
    if not deberta_path.exists():
        print(f"   ❌ ERROR: Model directory not found!")
        print(f"   Expected location: {deberta_path}")
        return False
    
    print(f"   ✅ Model directory exists")
    
    # Check for required files
    print(f"\n2️⃣  Checking required model files...")
    required_files = ['config.json', 'model.safetensors', 'tokenizer.json']
    all_present = True
    
    for file_name in required_files:
        file_path = deberta_path / file_name
        if file_path.exists():
            size = file_path.stat().st_size / (1024 * 1024)  # MB
            print(f"   ✅ {file_name} ({size:.1f} MB)")
        else:
            print(f"   ❌ {file_name} - MISSING!")
            all_present = False
    
    if not all_present:
        print(f"\n   ⚠️  Some required files are missing!")
        return False
    
    # Try to load the model
    print(f"\n3️⃣  Loading Thinker agent...")
    try:
        thinker = ThinkerAgent(model_name='deberta')
        print(f"   ✅ Thinker agent initialized")
        
        if thinker.model is None:
            print(f"   ❌ ERROR: Model failed to load!")
            print(f"   Check logs for details")
            return False
        
        print(f"   ✅ Model loaded successfully")
        print(f"   Model type: {'Lightweight' if hasattr(thinker, 'is_lightweight') and thinker.is_lightweight else 'Full Transformer'}")
        
    except Exception as e:
        print(f"   ❌ ERROR: Failed to initialize Thinker agent")
        print(f"   Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test with sample texts
    print(f"\n4️⃣  Testing model predictions...")
    test_texts = [
        ("Short text", "Hi there"),
        ("Technical content", "Machine learning uses neural networks for pattern recognition and classification tasks"),
        ("Long explanation", "The transformer architecture revolutionized natural language processing by introducing attention mechanisms that allow models to focus on relevant parts of the input sequence, enabling better understanding of context and relationships between words."),
        ("Question", "What is the difference between supervised and unsupervised learning?"),
    ]
    
    all_passed = True
    for desc, text in test_texts:
        try:
            score, confidence, explanation = thinker.evaluate(text)
            print(f"\n   📝 {desc}:")
            print(f"      Text: {text[:50]}...")
            print(f"      Score: {score:.4f}")
            print(f"      Confidence: {confidence:.4f}")
            print(f"      Explanation: {explanation[:80]}...")
            
            # Basic sanity checks
            if not (0.0 <= score <= 1.0):
                print(f"      ⚠️  WARNING: Score out of range [0, 1]")
                all_passed = False
            if not (0.0 <= confidence <= 1.0):
                print(f"      ⚠️  WARNING: Confidence out of range [0, 1]")
                all_passed = False
            
        except Exception as e:
            print(f"   ❌ ERROR testing '{desc}': {str(e)}")
            all_passed = False
    
    # Summary
    print(f"\n" + "=" * 60)
    if all_passed:
        print("✅ ALL TESTS PASSED!")
        print("=" * 60)
        print("\n🎉 Your Thinker (DeBERTa) model is working correctly!")
        print("\n💡 Next steps:")
        print("   1. Test with the API: ./test_models.sh")
        print("   2. Run full evaluation: python evaluate_models.py")
        print("   3. Start the backend: ./run.sh")
        return True
    else:
        print("❌ SOME TESTS FAILED")
        print("=" * 60)
        print("\n⚠️  Check the errors above and verify:")
        print("   1. Model files are complete")
        print("   2. Dependencies are installed (torch, transformers)")
        print("   3. Check logs for detailed error messages")
        return False

if __name__ == "__main__":
    success = test_thinker_model()
    sys.exit(0 if success else 1)

