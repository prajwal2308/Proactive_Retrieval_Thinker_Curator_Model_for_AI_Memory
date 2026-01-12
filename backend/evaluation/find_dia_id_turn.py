"""Find which turn contains a specific dia_id"""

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
print(f"🔍 Looking for dia_id: {target_dia_id}\n")

session_keys = sorted([k for k in conv_data.keys() 
                      if k.startswith("session_") and 
                      not k.endswith("_date_time") and 
                      not k.endswith("_summary") and
                      not k.endswith("_observation")],
                     key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0)

found = False
turn_index = 0

for session_key in session_keys:
    session_turns = conv_data.get(session_key, [])
    if isinstance(session_turns, list):
        for turn in session_turns:
            if isinstance(turn, dict):
                dia_id = turn.get("dia_id", "")
                if dia_id == target_dia_id:
                    found = True
                    text = turn.get("text", "")
                    speaker = turn.get("speaker", "")
                    print(f"✅ FOUND at turn index {turn_index}")
                    print(f"   Session: {session_key}")
                    print(f"   Speaker: {speaker}")
                    print(f"   Text: {text[:200]}...")
                    print(f"   Full text: {text}")
                    break
                turn_index += 1
    if found:
        break

if not found:
    print(f"❌ dia_id {target_dia_id} not found in conversation")
    print(f"   Total turns checked: {turn_index}")

# Show first 20 turns
print(f"\n📋 First 20 turns:")
turn_index = 0
for session_key in session_keys[:3]:  # First 3 sessions
    session_turns = conv_data.get(session_key, [])
    if isinstance(session_turns, list):
        for turn in session_turns[:10]:  # First 10 turns per session
            if isinstance(turn, dict) and "text" in turn:
                dia_id = turn.get("dia_id", "")
                text = turn.get("text", "")[:50]
                print(f"   Turn {turn_index}: dia_id={dia_id}, text={text}...")
                turn_index += 1
                if turn_index >= 20:
                    break
    if turn_index >= 20:
        break

