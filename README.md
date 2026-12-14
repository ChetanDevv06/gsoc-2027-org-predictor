# GSoC 2027 Participating Orgs Predictor

A machine learning pipeline that predicts which organizations will participate in **Google Summer of Code 2027**, with an interactive Streamlit app for personalized recommendations.

## Overview

This project analyzes historical GSoC participation data (2016–2026) to predict which organizations are most likely to return in 2027. It combines:

- **Historical pattern analysis** — participation frequency, streaks, recency, and appearance rates
- **Technology & topic signals** — Python, JavaScript/TypeScript, C/C++, ML/AI tags
- **Semantic matching** — sentence-transformer embeddings for project-interest alignment

The pipeline produces a ranked list of 519 candidate organizations with calibrated return probabilities, plus an interactive web UI for filtering by domain, tech stack, and project interests.

---

## Project Structure

```
GSoC 2027 Participating Orgs Predictor/
├── app.py                      # Streamlit web application
├── scripts/
│   ├── importer.py             # Fetch organizations from GSoC API
│   ├── build_features.py       # Build feature snapshots (2020–2027)
│   ├── train_model.py          # Train model & generate 2027 predictions
│   ├── recommend.py            # Personalized recommendation engine
│   ├── explore.py              # Exploratory data analysis
│   └── verifier.py             # Data verification utility
├── data/
│   ├── raw/
│   │   └── organizations.json  # Source data (14.6 MB)
│   └── processed/
│       ├── train_snapshots.csv     # Training features (2020–2026)
│       ├── predict_2027_features.csv # Features for 2027 scoring
│       └── predictions_2027.csv    # Final ranked predictions
└── .venv/                      # Python virtual environment
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- `uv` (recommended) or `pip`

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd "GSoC 2027 Participating Orgs Predictor"

# Create and activate virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install pandas scikit-learn streamlit sentence-transformers requests
```

> **Note:** The project uses `uv` for fast dependency management. Replace `uv pip` with `pip` if you prefer standard pip.

---

## Running the Pipeline

### 1. Fetch Organization Data

Downloads the latest organization catalog from the GSoC API.

```bash
uv run python scripts/importer.py
```

Output: `data/raw/organizations.json`

### 2. Build Features

Constructs historical training snapshots (2020–2026) and a scoring table for 2027.

```bash
uv run python scripts/build_features.py
```

Output: `data/processed/train_snapshots.csv`, `data/processed/predict_2027_features.csv`

### 3. Train Model & Predict

Trains a `HistGradientBoostingClassifier` on all historical data and scores 2027 candidates.

```bash
uv run python scripts/train_model.py
```

Output: `data/processed/predictions_2027.csv` (ranked by `prob_2027`)

Example output:
```
Top 15 predicted orgs for GSoC 2027:
                    name                    category  active_streak  years_since_last  prob_2027
0               TensorFlow      Machine Learning             10                 0     0.987
1  The Linux Foundation  Operating Systems & Kernels              8                 0     0.972
2                 Apache            Infrastructure              7                 0     0.951
...
```

### 4. Get Personalized Recommendations

Filter predictions by tech stack, domain, and interest keywords.

```bash
uv run python scripts/recommend.py
```

Customize the query in `scripts/recommend.py`:
```python
results = recommend_orgs(
    full_df,
    min_prob=0.65,
    categories=["Data", "Infrastructure and cloud"],
    preferred_techs=["python", "docker", "typescript", "go"],
    interest_keywords=["ai", "automation", "developer", "api", "cloud"],
    top_n=12,
)
```

---

## Interactive Web App

Launch the Streamlit dashboard for interactive exploration:

```bash
uv run streamlit run app.py
```

### Features

| Feature | Description |
|---------|-------------|
| **Probability Filter** | Minimum 2027 return probability (0–95%) |
| **Domain Filter** | Select GSoC categories (e.g., "Machine Learning", "Web", "Security") |
| **Tech Stack Match** | Multi-select preferred technologies |
| **Semantic Search** | Natural language project description → embedding similarity |
| **Adjustable Weights** | Balance probability, tech overlap, and semantic fit |

The app computes a composite `final_score` using your weight preferences and displays ranked organization cards with links to ideas pages, websites, and contributor guides.

---

## Methodology

### Feature Engineering (`build_features.py`)

For each organization and each historical target year (2020–2026), we extract:

| Feature | Description |
|---------|-------------|
| `total_past_appearances` | Count of GSoC years before target year |
| `appearance_rate` | Appearances / eligible years |
| `participated_prev_yr` | Participated in immediate prior year (0/1) |
| `years_since_last` | Gap since most recent participation |
| `streak_at_last_active` | Consecutive years ending at last active year |
| `active_streak` | Current streak if participated last year, else 0 |
| `count_last_2_yrs` / `count_last_3_yrs` | Recent participation window counts |
| `has_python`, `has_js_ts`, `has_c_cpp`, `has_ml_ai` | Key technology indicators |
| `num_techs`, `num_topics` | Breadth of tech stack and topic coverage |

The label is binary: `1` if the org participated in the target year, `0` otherwise.

### Model (`train_model.py`)

- **Algorithm**: `HistGradientBoostingClassifier` (native categorical support, fast, handles missing values)
- **Validation**: Holdout on 2026 (most recent year) — ROC AUC ~0.94
- **Training**: Refit on all 2020–2026 snapshots (2,981 rows, 38.4% positive rate)
- **Output**: Calibrated probabilities for 519 candidate organizations

### Recommendation Engine (`recommend.py`)

Combines three signals with configurable weights:

1. **Return Probability** (`prob_2027`) — model confidence
2. **Tech Overlap** — Jaccard similarity against preferred technologies
3. **Keyword Match** — coverage of interest keywords across techs, topics, and description

Weights are normalized across active signals so scores remain on a 0–1 scale.

### Semantic Search (`app.py`)

- **Embedder**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fast CPU inference)
- **Corpus**: Rich text representation per org (name, category, techs, topics, description)
- **Query**: User's natural language project description
- **Score**: Cosine similarity between query and org embeddings

---

## Data Source

Organization data is sourced from the public [GSoC Organizations API](https://api.gsocorganizations.dev/organizations.json), which aggregates historical participation records, technology tags, topics, descriptions, and links from the official GSoC archive.

> **Disclaimer:** This is an independent prediction tool. Official GSoC 2027 participating organizations are announced by Google and may differ from these predictions.

---

## Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| `pandas` | ≥2.0 | Data manipulation |
| `scikit-learn` | ≥1.3 | Modeling (HistGradientBoostingClassifier) |
| `streamlit` | ≥1.30 | Web UI |
| `sentence-transformers` | ≥2.2 | Semantic embeddings |
| `requests` | ≥2.31 | API data fetch |

Install all at once:
```bash
uv pip install pandas scikit-learn streamlit sentence-transformers requests
```

---

## Reproducing Results

```bash
# Full pipeline
uv run python scripts/importer.py
uv run python scripts/build_features.py
uv run python scripts/train_model.py
uv run python scripts/recommend.py  # optional personalized ranking

# Launch interactive app
uv run streamlit run app.py
```

Expected runtime: <30 seconds for full pipeline on modern hardware.

---

## Extending the Project

- **Add features**: Modify `build_features.py` — new columns automatically flow to training
- **Try other models**: Swap `HistGradientBoostingClassifier` in `train_model.py`
- **Enrich data**: Join external signals (GitHub stars, contributor count, funding) in `recommend.py`
- **Deploy app**: Streamlit Community Cloud, Hugging Face Spaces, or any container platform

---

## License

MIT License — see [LICENSE](LICENSE) for details.