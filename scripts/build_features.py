import json
import os
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

candidate_raw_paths = [
    PROJECT_ROOT / "data" / "raw" / "organizations.json",
    PROJECT_ROOT / "organizations.json",
]

raw_path = next((p for p in candidate_raw_paths if p.exists()), None)
if raw_path is None:
    raise FileNotFoundError(
        f"Could not find organizations.json in {[str(p) for p in candidate_raw_paths]}"
    )

out_dir = PROJECT_ROOT / "data" / "processed"
os.makedirs(out_dir, exist_ok=True)

with open(raw_path, "r", encoding="utf-8") as f:
    orgs = json.load(f)


def get_year_set(yrs):
    if isinstance(yrs, dict):
        return {int(k) for k, v in yrs.items() if v}
    if isinstance(yrs, list):
        return {int(y) for y in yrs}
    return set()


def build_snapshot(orgs_list, target_year, min_history_year=2016):
    """Build one row per org to predict participation in `target_year` using `< target_year`."""
    hist_years = [y for y in range(min_history_year, target_year)]
    rows = []

    for idx, org in enumerate(orgs_list):
        yr_set = get_year_set(org.get("years"))
        past_active = sorted(y for y in yr_set if min_history_year <= y < target_year)

        if not past_active:
            continue

        last_yr = past_active[-1]
        years_since_last = (target_year - 1) - last_yr
        participated_prev_yr = int(last_yr == (target_year - 1))

        streak = 0
        cursor = last_yr
        while cursor in yr_set and cursor >= min_history_year:
            streak += 1
            cursor -= 1

        active_streak = streak if participated_prev_yr else 0

        last_2_yrs = {target_year - 1, target_year - 2}
        last_3_yrs = {target_year - 1, target_year - 2, target_year - 3}

        techs = [t.lower().strip() for t in (org.get("technologies") or []) if isinstance(t, str)]
        topics = [t.lower().strip() for t in (org.get("topics") or []) if isinstance(t, str)]

        rows.append({
            "org_id": idx,
            "name": org.get("name", ""),
            "target_year": target_year,
            "category": org.get("category") or "Unknown",
            "num_techs": len(set(techs)),
            "num_topics": len(set(topics)),
            "has_python": int("python" in techs),
            "has_js_ts": int(("javascript" in techs) or ("typescript" in techs)),
            "has_c_cpp": int(("c" in techs) or ("c++" in techs)),
            "has_ml_ai": int(any(k in t for t in techs + topics for k in ["machine learning", "deep learning", "ai"])),
            "total_past_appearances": len(past_active),
            "appearance_rate": len(past_active) / max(len(hist_years), 1),
            "participated_prev_yr": participated_prev_yr,
            "years_since_last": years_since_last,
            "streak_at_last_active": streak,
            "active_streak": active_streak,
            "count_last_2_yrs": len(yr_set & last_2_yrs),
            "count_last_3_yrs": len(yr_set & last_3_yrs),
            "label": int(target_year in yr_set),
        })

    return pd.DataFrame(rows)


train_df = pd.concat(
    [build_snapshot(orgs, yr) for yr in range(2020, 2027)],
    ignore_index=True,
)
predict_2027_df = build_snapshot(orgs, 2027)

train_df.to_csv(out_dir / "train_snapshots.csv", index=False)
predict_2027_df.to_csv(out_dir / "predict_2027_features.csv", index=False)

print("Training rows:", len(train_df), "| Positive rate:", round(train_df["label"].mean(), 3))
print("2027 candidate orgs:", len(predict_2027_df))