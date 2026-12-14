import json
from collections import Counter
import pandas as pd

with open("../data/raw/organizations.json", "r", encoding="utf-8") as f:
    orgs = json.load(f)

df = pd.DataFrame(orgs)

print("Shape:", df.shape)
print("\nTop categories:")
print(df["category"].value_counts(dropna=False).head(10))

# Inspect year coverage across the dataset
all_years = Counter()
for yrs in df["years"].dropna():
    if isinstance(yrs, dict):
        all_years.update(yrs.keys())
    elif isinstance(yrs, list):
        all_years.update(yrs)

print("\nOrgs per year:")
for yr in sorted(all_years.keys()):
    print(f"  {yr}: {all_years[yr]}")

# Inspect messy vs. clean tech tags
tech_counter = Counter()
for techs in df["technologies"].dropna():
    if isinstance(techs, list):
        tech_counter.update(techs)

print("\nTop 20 raw technologies:")
for tech, count in tech_counter.most_common(20):
    print(f"  {tech}: {count}")