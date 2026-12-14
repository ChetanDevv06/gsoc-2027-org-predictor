import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "organizations.json"
PRED_PATH = PROJECT_ROOT / "data" / "processed" / "predictions_2027.csv"


def load_enriched_predictions() -> pd.DataFrame:
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        orgs = json.load(f)

    meta_rows = []
    for idx, org in enumerate(orgs):
        techs = [t.lower().strip() for t in (org.get("technologies") or []) if isinstance(t, str)]
        topics = [t.lower().strip() for t in (org.get("topics") or []) if isinstance(t, str)]
        meta_rows.append({
            "org_id": idx,
            "tech_list": sorted(set(techs)),
            "topic_list": sorted(set(topics)),
            "description": org.get("description") or "",
            "url": org.get("url") or "",
            "ideas_url": org.get("ideas_url") or "",
        })

    meta_df = pd.DataFrame(meta_rows)
    preds_df = pd.read_csv(PRED_PATH)
    return preds_df.merge(meta_df, on="org_id", how="left")


def recommend_orgs(
    df: pd.DataFrame,
    min_prob: float = 0.65,
    categories: list[str] | None = None,
    preferred_techs: list[str] | None = None,
    interest_keywords: list[str] | None = None,
    prob_weight: float = 0.50,
    tech_weight: float = 0.30,
    keyword_weight: float = 0.20,
    top_n: int = 15,
) -> pd.DataFrame:
    filtered = df[df["prob_2027"] >= min_prob].copy()

    if categories:
        cat_lower = {c.lower().strip() for c in categories}
        filtered = filtered[filtered["category"].str.lower().str.strip().isin(cat_lower)]

    tech_set = {t.lower().strip() for t in (preferred_techs or []) if t.strip()}
    kw_list = [k.lower().strip() for k in (interest_keywords or []) if k.strip()]

    def score_row(row):
        row_techs = set(row["tech_list"])
        row_topics = set(row["topic_list"])
        desc_lower = str(row["description"]).lower()

        # 1. Tech overlap score (0.0 to 1.0)
        if tech_set:
            tech_score = len(row_techs & tech_set) / len(tech_set)
        else:
            tech_score = 0.0

        # 2. Keyword match across topics, techs, and description (0.0 to 1.0)
        if kw_list:
            text_blob = f"{' '.join(row_topics)} {' '.join(row_techs)} {desc_lower}"
            kw_hits = sum(1 for kw in kw_list if kw in text_blob)
            kw_score = kw_hits / len(kw_list)
        else:
            kw_score = 0.0

        # Normalize weights across active signals so scores stay on a 0..1 scale
        active_weights = [(prob_weight, float(row["prob_2027"]))]
        if tech_set:
            active_weights.append((tech_weight, tech_score))
        if kw_list:
            active_weights.append((keyword_weight, kw_score))

        total_w = sum(w for w, _ in active_weights)
        match_score = sum(w * val for w, val in active_weights) / total_w

        matched_techs = sorted(row_techs & tech_set)
        return pd.Series({
            "tech_overlap": round(tech_score, 3),
            "kw_match": round(kw_score, 3),
            "match_score": round(match_score, 4),
            "matched_techs": ", ".join(matched_techs) if matched_techs else "-",
        })

    if filtered.empty:
        return filtered

    scores = filtered.apply(score_row, axis=1)
    ranked = pd.concat([filtered, scores], axis=1)
    ranked = ranked.sort_values(["match_score", "prob_2027"], ascending=False).head(top_n)
    return ranked.reset_index(drop=True)


if __name__ == "__main__":
    full_df = load_enriched_predictions()

    # Example query — customize min_prob, categories, preferred_techs, and interest_keywords
    results = recommend_orgs(
        full_df,
        min_prob=0.65,
        categories=None,  # e.g., ["Data", "Infrastructure and cloud", "Programming languages"]
        preferred_techs=["python", "docker", "typescript", "go"],
        interest_keywords=["ai", "automation", "developer", "api", "cloud"],
        top_n=12,
    )

    cols = [
        "name",
        "category",
        "prob_2027",
        "match_score",
        "matched_techs",
        "ideas_url",
    ]
    print(results[cols].to_string(index=False))