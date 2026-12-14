import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "organizations.json"
PRED_PATH = PROJECT_ROOT / "data" / "processed" / "predictions_2027.csv"

st.set_page_config(page_title="GSoC 2027 Org Scout", page_icon="🧭", layout="wide")


@st.cache_data
def load_org_data() -> pd.DataFrame:
    if not PRED_PATH.exists():
        raise FileNotFoundError(
            f"Missing {PRED_PATH}. Run build_features.py and train_model.py first."
        )
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        orgs = json.load(f)

    meta_rows = []
    for idx, org in enumerate(orgs):
        techs = sorted({t.lower().strip() for t in (org.get("technologies") or []) if isinstance(t, str)})
        topics = sorted({t.lower().strip() for t in (org.get("topics") or []) if isinstance(t, str)})
        years = org.get("years") or []
        if isinstance(years, dict):
            yr_list = sorted(int(k) for k, v in years.items() if v)
        elif isinstance(years, list):
            yr_list = sorted(int(y) for y in years)
        else:
            yr_list = []

        desc = org.get("description") or ""
        embed_text = (
            f"Organization: {org.get('name', '')}. "
            f"Category: {org.get('category') or 'Unknown'}. "
            f"Technologies: {', '.join(techs)}. "
            f"Topics: {', '.join(topics)}. "
            f"Description: {desc}"
        )

        meta_rows.append({
            "org_id": idx,
            "tech_list": techs,
            "topic_list": topics,
            "years_list": yr_list,
            "last_active_year": max(yr_list) if yr_list else None,
            "description": desc,
            "url": org.get("url") or "",
            "ideas_url": org.get("ideas_url") or "",
            "guide_url": org.get("guide_url") or "",
            "embed_text": embed_text,
        })

    meta_df = pd.DataFrame(meta_rows)
    preds_df = pd.read_csv(PRED_PATH)
    return preds_df.merge(meta_df, on="org_id", how="left")


@st.cache_resource
def load_embedder() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_data
def compute_org_embeddings(texts: tuple[str, ...]) -> np.ndarray:
    model = load_embedder()
    return model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def main():
    st.title("GSoC 2027 Organization Scout")
    st.caption(
        "Rank high-probability GSoC 2027 organizations by return likelihood, tech stack overlap, and semantic project fit."
    )

    df = load_org_data()

    all_categories = sorted(df["category"].dropna().unique().tolist())
    all_techs = sorted({t for sub in df["tech_list"] for t in sub})

    # Sidebar controls
    with st.sidebar:
        st.header("Filters & Preferences")

        min_prob = st.slider(
            "Minimum 2027 Return Probability",
            min_value=0.0,
            max_value=0.95,
            value=0.65,
            step=0.05,
        )

        selected_categories = st.multiselect(
            "Domains / Categories",
            options=all_categories,
            default=[],
        )

        selected_techs = st.multiselect(
            "Preferred Technologies",
            options=all_techs,
            default=[t for t in ["python", "docker", "typescript", "go"] if t in all_techs],
        )

        vibe_query = st.text_area(
            "Ideal Project / Topic Description (Semantic Search)",
            value="developer tools, APIs, cloud automation, and applied AI workflows",
            height=90,
        )

        st.divider()
        st.subheader("Ranking Weights")
        w_prob = st.slider("2027 Probability Weight", 0.0, 1.0, 0.45, 0.05)
        w_tech = st.slider("Tech Overlap Weight", 0.0, 1.0, 0.30, 0.05)
        w_sem = st.slider("Semantic Fit Weight", 0.0, 1.0, 0.25, 0.05)

        top_n = st.slider("Organizations to Display", min_value=5, max_value=40, value=15, step=5)

    # Filter rows
    filtered = df[df["prob_2027"] >= min_prob].copy()
    if selected_categories:
        filtered = filtered[filtered["category"].isin(selected_categories)]

    if filtered.empty:
        st.warning("No organizations matched your current probability and domain filters. Try lowering the threshold.")
        return

    # Semantic similarity against full org corpus, then align to filtered rows
    org_embs = compute_org_embeddings(tuple(df["embed_text"].tolist()))
    if vibe_query.strip():
        model = load_embedder()
        q_emb = model.encode([vibe_query.strip()], normalize_embeddings=True, show_progress_bar=False)
        sim_all = cosine_similarity(q_emb, org_embs)[0]
        sim_map = dict(zip(df["org_id"], sim_all))
        filtered["semantic_score"] = filtered["org_id"].map(sim_map).clip(0.0, 1.0)
    else:
        filtered["semantic_score"] = 0.0

    tech_set = set(selected_techs)
    if tech_set:
        filtered["tech_overlap"] = filtered["tech_list"].apply(
            lambda t_list: len(set(t_list) & tech_set) / len(tech_set)
        )
        filtered["matched_techs"] = filtered["tech_list"].apply(
            lambda t_list: ", ".join(sorted(set(t_list) & tech_set)) or "-"
        )
    else:
        filtered["tech_overlap"] = 0.0
        filtered["matched_techs"] = "-"

    active_terms = [(w_prob, filtered["prob_2027"])]
    if tech_set and w_tech > 0:
        active_terms.append((w_tech, filtered["tech_overlap"]))
    if vibe_query.strip() and w_sem > 0:
        active_terms.append((w_sem, filtered["semantic_score"]))

    weight_sum = sum(w for w, _ in active_terms)
    if weight_sum > 0:
        filtered["final_score"] = sum(w * s for w, s in active_terms) / weight_sum
    else:
        filtered["final_score"] = filtered["prob_2027"]

    ranked = filtered.sort_values(["final_score", "prob_2027"], ascending=False).head(top_n).reset_index(drop=True)

    # Top summary metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Matching Candidates", len(filtered))
    m2.metric("Highest 2027 Prob", f"{ranked['prob_2027'].max():.1%}")
    m3.metric("Top Match Score", f"{ranked['final_score'].max():.3f}")

    st.divider()

    # Render cards
    for _, row in ranked.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            with c1:
                st.subheader(row["name"])
                st.write(
                    f"**Category:** {row['category']}  |  "
                    f"**Last Active:** {row['last_active_year']}  |  "
                    f"**Matched Tech:** `{row['matched_techs']}`"
                )
                if row["description"]:
                    st.write(row["description"])
                links = []
                if row["ideas_url"]:
                    links.append(f"[Ideas List]({row['ideas_url']})")
                if row["url"]:
                    links.append(f"[Website]({row['url']})")
                if row["guide_url"]:
                    links.append(f"[Contributor Guide]({row['guide_url']})")
                if links:
                    st.markdown(" • ".join(links))
            with c2:
                st.metric("Match Score", f"{row['final_score']:.3f}")
                st.metric("2027 Prob", f"{row['prob_2027']:.1%}")
                st.caption(f"Semantic: {row['semantic_score']:.2f}")


if __name__ == "__main__":
    main()