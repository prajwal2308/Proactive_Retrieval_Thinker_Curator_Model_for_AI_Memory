"""Check session dates to understand how to get the actual date"""

import json
from pathlib import Path

LOCOMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "locomo" / "data"

# Load dataset
data_file = LOCOMO_DATA_PATH / "locomo10.json"
with open(data_file, 'r') as f:
    conversations = json.load(f)

conversation = conversations[0]
conv_data = conversation.get("conversation", {})

# Find session_1 date
print("📅 Session Dates:\n")
for key in sorted(conv_data.keys()):
    if key.endswith("_date_time"):
        session_num = key.replace("session_", "").replace("_date_time", "")
        date_time = conv_data[key]
        print(f"   {key}: {date_time}")

# Find turn with dia_id 'D1:3'
target_dia_id = "D1:3"
print(f"\n🔍 Turn with dia_id {target_dia_id}:\n")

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
                    
                    print(f"   Session: {session_key}")
                    print(f"   Date: {session_date}")
                    print(f"   Speaker: {speaker}")
                    print(f"   Text: {text}")
                    break

