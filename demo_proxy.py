#!/usr/bin/env python3
"""
Demo script to show the value proposition of Thinker-Curator LLM Proxy
vs Direct API calls

Usage:
    python demo_proxy.py
"""

import requests
import json
from typing import Dict, Any

PROXY_URL = "http://localhost:8001"


def demo_direct_api_vs_proxy():
    """Demonstrate the difference between direct API and proxy"""
    
    print("=" * 80)
    print("DEMO: Thinker-Curator LLM Proxy vs Direct API Call")
    print("=" * 80)
    print()
    
    # Example user message
    user_message = "What was my order status yesterday?"
    conversation_id = "demo_customer_12345"
    
    print(f"User Message: '{user_message}'")
    print()
    print("-" * 80)
    print("SCENARIO 1: Direct API Call (No Context)")
    print("-" * 80)
    print("""
Company Software → LLM API → Response

Problem:
- LLM has NO context about past orders
- Generic response: "I don't have information about your orders"
- User must provide order number manually
""")
    
    print("-" * 80)
    print("SCENARIO 2: With Thinker-Curator Proxy (Automatic Context)")
    print("-" * 80)
    print()
    
    try:
        # Call the proxy
        response = requests.post(
            f"{PROXY_URL}/api/llm-proxy/chat",
            json={
                "user_message": user_message,
                "conversation_id": conversation_id,
                "top_k_memories": 5,
                "min_relevance_score": 0.5,
                "include_salience_analysis": True
            },
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print("✅ Proxy Response Received")
            print()
            print(f"LLM Response: {result['llm_response'][:200]}...")
            print()
            print("📊 Metrics:")
            print(f"  - Memories Retrieved: {result['memory_count']}")
            print(f"  - Context Length: {result['context_length']} characters")
            print(f"  - Context Expansion: {result['direct_api_comparison']['context_expansion_ratio']}x")
            print(f"  - Additional Tokens: {result['direct_api_comparison']['additional_tokens']}")
            print()
            
            if result['retrieved_memories']:
                print("📝 Retrieved Memories:")
                for i, mem in enumerate(result['retrieved_memories'][:3], 1):
                    print(f"  {i}. Relevance: {mem['relevance_score']:.2f}")
                    print(f"     Text: {mem['text'][:80]}...")
                    print()
            
            if result.get('salience_analysis'):
                sal = result['salience_analysis']
                print("🎯 Salience Analysis (Current Message):")
                print(f"  - Thinker Score: {sal['thinker_score']:.2f} (semantic importance)")
                print(f"  - Curator Score: {sal['curator_score']:.2f} (practical relevance)")
                print(f"  - Final Score: {sal['final_score']:.2f}")
                print(f"  - Decision: {sal['decision']}")
                print()
            
            print("💡 Value Proposition:")
            print(f"  {result['direct_api_comparison']['value_proposition']}")
            print()
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Cannot connect to proxy server")
        print(f"   Make sure the backend is running at {PROXY_URL}")
        print("   Start it with: cd backend && source venv/bin/activate && uvicorn app.main:app --reload")
    except Exception as e:
        print(f"❌ Error: {e}")


def show_comparison():
    """Show the comparison explanation"""
    print("=" * 80)
    print("VALUE PROPOSITION COMPARISON")
    print("=" * 80)
    print()
    
    try:
        response = requests.get(f"{PROXY_URL}/api/llm-proxy/comparison")
        
        if response.status_code == 200:
            comparison = response.json()
            
            print(comparison['title'])
            print()
            
            print("Direct API Workflow:")
            for step, desc in comparison['direct_api_workflow'].items():
                if step == 'limitations':
                    print(f"  Limitations:")
                    for lim in desc:
                        print(f"    - {lim}")
                else:
                    print(f"  {step}: {desc}")
            print()
            
            print("Proxy Workflow:")
            for step, desc in comparison['proxy_workflow'].items():
                if step == 'benefits':
                    print(f"  Benefits:")
                    for benefit in desc:
                        print(f"    ✓ {benefit}")
                else:
                    print(f"  {step}: {desc}")
            print()
            
            print("Real-World Scenarios:")
            for scenario, details in comparison['real_world_scenarios'].items():
                print(f"  {scenario.replace('_', ' ').title()}:")
                print(f"    Problem: {details['problem']}")
                print(f"    Direct API: {details['direct_api']}")
                print(f"    With Proxy: {details['with_proxy']}")
                print()
            
        else:
            print(f"❌ Error: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    print()
    print("🚀 Thinker-Curator LLM Proxy Demo")
    print()
    
    # Show comparison first
    show_comparison()
    print()
    
    # Then demo the actual proxy
    demo_direct_api_vs_proxy()
    
    print("=" * 80)
    print("Demo Complete!")
    print("=" * 80)
    print()
    print("Next Steps:")
    print("  1. Try the API: http://localhost:8001/docs")
    print("  2. Read VALUE_PROPOSITION.md for detailed explanation")
    print("  3. Read INTEGRATION_GUIDE.md for code examples")
    print()
