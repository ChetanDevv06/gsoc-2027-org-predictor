import requests

url = "https://api.gsocorganizations.dev/organizations.json"
response = requests.get(url)
response.raise_for_status()

with open("../data/raw/organizations.json", "w", encoding="utf-8") as f:
    f.write(response.text)

print("Saved organizations.json successfully!")