import json

with open("../data/raw/organizations.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total organizations loaded: {len(data)}")
print("Sample keys:", list(data[0].keys()))