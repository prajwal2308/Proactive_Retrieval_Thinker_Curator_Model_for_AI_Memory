"""Check what the D1:3 turn looks like and why it might be discarded"""

import json
from pathlib import Path

LOCOMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "locomo" / "data"

# Load dataset
data_file = LOCOMO_DATA_PATH / "locomo10.json"
with open(data_file, 'r') as f:
    conversations = json.load(f)

conversation = conversations[0]
conv_data = conversation.get("conversation", {})

# Find turn with dia_id 'D1:3'
target_dia_id = "D1:3"
print(f"🔍 Analyzing turn with dia_id: {target_dia_id}\n")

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
            if isinstance(turn, dict):
                dia_id = turn.get("dia_id", "")
                if dia_id == target_dia_id:
                    text = turn.get("text", "")
                    speaker = turn.get("speaker", "")
                    session_date_key = f"{session_key}_date_time"
                    session_date = conv_data.get(session_date_key, "N/A")
                    
                    # Format as it would be sent to API
                    if speaker and text:
                        user_message = f"{speaker}: {text}"
                    else:
                        user_message = text
                    
                    print(f"Session: {session_key}")
                    print(f"Date: {session_date}")
                    print(f"Speaker: {speaker}")
                    print(f"Original text: {text}")
                    print(f"Formatted message: {user_message}")
                    print(f"Message length: {len(user_message)} chars")
                    print(f"Word count: {len(user_message.split())} words")
                    print()
                    
                    # Analyze why it might be discarded
                    print("📊 Why might this be discarded?")
                    print(f"   - Short message: {len(user_message) < 50}")
                    print(f"   - Contains 'yesterday': {'yesterday' in text.lower()}")
                    print(f"   - Contains date info: {any(w in text.lower() for w in ['may', '2023', 'date'])}")
                    print(f"   - Contains factual info: {any(w in text.lower() for w in ['went', 'support group', 'lgbtq'])}")
                    print()
                    print("💡 This message contains:")
                    print("   ✅ Factual information (went to support group)")
                    print("   ✅ Temporal reference (yesterday)")
                    print("   ✅ Important event (LGBTQ support group)")
                    print()
                    print("❌ But Thinker-Curator might discard it because:")
                    print("   - It's relatively short")
                    print("   - 'yesterday' is vague without session date context")
                    print("   - Thinker/Curator models might not recognize importance")
                    break

