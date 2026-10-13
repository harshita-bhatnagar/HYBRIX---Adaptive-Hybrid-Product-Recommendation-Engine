# HYBRIX — Adaptive Hybrid Product Recommendation Engine

> An adaptive hybrid recommendation system combining Collaborative Filtering and Content-Based Filtering to generate personalized product recommendations from real-world e-commerce behavior.

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?logo=streamlit)
![Scikit Learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Scikit Surprise](https://img.shields.io/badge/CF-Scikit--Surprise-green)
![Dataset](https://img.shields.io/badge/Dataset-Retailrocket-purple)

---

##  Overview

**HYBRIX** is an adaptive hybrid product recommendation engine designed for e-commerce environments where user behavior is highly sparse and explicit ratings are unavailable.

The system combines:

- **Collaborative Filtering (CF)** using SVD-based matrix factorization
- **Content-Based Filtering (CBF)** using TF-IDF and cosine similarity
- **Adaptive Hybrid Recommendation** using a user-specific weighting mechanism
- **Ranking-based Evaluation** using Precision@K, Recall@K and NDCG@K
- **Interactive Streamlit Frontend** for demonstrating recommendations, model behavior and evaluation

The system was implemented as a modular Python pipeline and evaluated end-to-end on the **Retailrocket e-commerce dataset**.

---

##  Problem Statement

Traditional recommendation systems face several challenges in real-world e-commerce environments:

- Extremely sparse user-item interactions
- Limited interaction history for many users
- Difficulty recommending products to users with little behavioral data
- Popularity bias toward frequently interacted products
- Lack of transparency in recommendation decisions

The Retailrocket dataset used in this project is particularly sparse, with a **99.9992% sparse user-item interaction matrix** and a median of only **1 interaction per user**.

HYBRIX addresses the sparsity problem by combining behavioral signals from Collaborative Filtering with item-level similarity from Content-Based Filtering.

---

##  Key Idea

Instead of relying completely on one recommendation technique, HYBRIX dynamically balances the contribution of CF and CBF according to the user's interaction history.

The final recommendation score is calculated as:

```text
Final Score = α × CF Score + (1 − α) × CBF Score
```

where `α` is determined from the user's interaction history.

```text
α = min(interaction_count / 10, 0.9)
```

with a minimum value of `0.1`.

Therefore:

- Users with little interaction history → stronger CBF contribution
- Users with richer interaction history → stronger CF contribution

This makes the system adaptive to different user-history conditions.

---

##  System Architecture

HYBRIX follows a modular five-layer recommendation pipeline with an additional presentation layer and Streamlit UI.

```text
                    ┌─────────────────────┐
                    │  Retailrocket Data  │
                    │ Events + Metadata   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Preprocessing     │
                    │                     │
                    │ • Data validation   │
                    │ • Interaction       │
                    │   weighting         │
                    │ • User-item matrix  │
                    │ • TF-IDF vectors    │
                    └──────────┬──────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
       ┌──────────────────┐       ┌──────────────────┐
       │ Collaborative    │       │ Content-Based    │
       │ Filtering        │       │ Filtering        │
       │                  │       │                  │
       │ SVD              │       │ TF-IDF           │
       │ Matrix           │       │ Cosine           │
       │ Factorization    │       │ Similarity       │
       └────────┬─────────┘       └────────┬─────────┘
                │                          │
                └─────────────┬────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │  Hybrid Combiner    │
                    │                     │
                    │ Adaptive α weighting│
                    │ Score normalization │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Ranked Top-N        │
                    │ Recommendations     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   HYBRIX Frontend   │
                    │     Streamlit       │
                    └─────────────────────┘
```

---

##  Recommendation Pipeline

### 1. Data Layer

The system uses the **Retailrocket e-commerce dataset**, containing:

- User interaction events
- Product metadata
- Product category hierarchy

The interaction events include:

- `view`
- `addtocart`
- `transaction`

Since the dataset contains no explicit ratings, interaction types are converted into weighted implicit feedback:

| Event | Weight |
|---|---:|
| View | 1 |
| Add to Cart | 2 |
| Transaction | 3 |

These weighted interactions are used as pseudo-ratings for the collaborative filtering model.

---

### 2. Preprocessing

The preprocessing module:

- Loads interaction data
- Collapses repeated user-product interactions
- Resolves product metadata
- Validates the data contract
- Removes interactions without matching metadata
- Constructs the user-item interaction matrix
- Generates product content documents
- Creates TF-IDF representations

Because Retailrocket does not contain natural-language product descriptions, product content documents are constructed using category information and hashed product properties.

---

### 3. Collaborative Filtering

HYBRIX uses **SVD matrix factorization** through `scikit-surprise`.

The model learns latent representations of users and products from historical interaction behavior.

Conceptually:

```text
User × Product Interaction Matrix
                │
                ▼
             SVD
                │
                ▼
       Latent User Factors
       Latent Item Factors
                │
                ▼
       Predicted CF Scores
```

Collaborative Filtering is particularly useful for users with sufficient interaction history.

---

### 4. Content-Based Filtering

The Content-Based Filtering module uses:

- TF-IDF vectorization
- Cosine similarity

Products are represented using their category and available property information.

The system calculates similarity between products and recommends products that are similar to items from the user's interaction history.

CBF is especially valuable for sparse and low-history users.

---

### 5. Adaptive Hybrid Combiner

The CF and CBF scores are normalized before being combined.

```text
                 CF Score
                    │
                    ▼
              Normalize 0–1
                    │
                    │ × α
                    │
                    ├──────────┐
                               │
                               ▼
                         Final Score
                               ▲
                    ┌──────────┘
                    │ × (1 − α)
                    │
              Normalize 0–1
                    ▲
                    │
                 CBF Score
```

The adaptive weighting mechanism allows HYBRIX to shift between collaborative and content-based signals depending on how much interaction history a user has.

---

##  Dataset

HYBRIX uses the **Retailrocket Recommender System Dataset**, a real-world e-commerce behavioral dataset.

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total events | 2,756,101 |
| Unique visitors | 1,407,580 |
| Unique raw items | 235,061 |
| Products with metadata | 417,053 |
| Median events/user | 1 |
| User-item matrix sparsity | 99.9992% |
| Interactions after weighting/collapsing | 2,145,179 |
| Interactions used for modeling | 1,924,478 |
| Final CF matrix | 1,236,032 × 185,246 |
| Final TF-IDF vocabulary | 127,283 tokens |

The dataset contains approximately:

- 96.67% views
- 2.52% add-to-cart events
- 0.81% transactions

Approximately 10.29% of weighted interactions are removed because corresponding product metadata cannot be resolved.

---

##  HYBRIX Streamlit Dashboard

The project includes an interactive Streamlit presentation layer called **HYBRIX**.

The frontend provides three main sections:

###  Discover

Select a user and view personalized Top-N product recommendations.

The interface also provides a **"Why this one?"** explanation based on the scores already generated by the recommendation pipeline.

### ⚙️ Under the Hood

Provides visibility into:

- Recommendation pipeline
- Dataset statistics
- Model components
- CF/CBF/hybrid behavior
- Data characteristics

###  Comparison

Allows users to:

- Select evaluation sample size
- Select K
- Run the evaluation pipeline
- Compare HYBRIX against a popularity baseline
- Visualize ranking metrics

> **Note:** The current Comparison page inherits the evaluation-cache issue identified during the project audit. Therefore, its displayed effectiveness numbers should be treated as provisional until the evaluation path is re-run with corrected cache handling.

---

##  Evaluation

Because Retailrocket contains implicit feedback rather than explicit ratings, the primary evaluation metrics are:

### Precision@K

Measures the proportion of recommended items that are relevant.

### Recall@K

Measures how many relevant items are successfully retrieved in the top-K recommendations.

### NDCG@K

Measures ranking quality while giving greater importance to relevant items appearing higher in the recommendation list.

RMSE is retained only as a secondary diagnostic metric because the dataset does not contain true explicit ratings.

---

##  Project Structure

```text
recomm_engine/
│
├── data/
│   └── .gitkeep
│
├── plots/
│   ├── event_distribution.png
│   └── events_per_user.png
│
├── src/
│   │
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── cf_model.py
│   │   ├── cbf_model.py
│   │   ├── eda.py
│   │   ├── evaluate.py
│   │   ├── hybrid.py
│   │   ├── main.py
│   │   ├── preprocessing.py
│   │   └── requirements.txt
│   │
│   └── frontend/
│       ├── __init__.py
│       ├── app.py
│       ├── config.toml
│       ├── dashboard_utils.py
│       └── requirements.txt
│
├── .gitignore
└── README.md
```

---

##  Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Collaborative Filtering | Scikit-Surprise |
| Matrix Factorization | SVD |
| Content-Based Filtering | Scikit-learn |
| Text Representation | TF-IDF |
| Similarity | Cosine Similarity |
| Evaluation | Scikit-learn, Scikit-Surprise, Custom Metrics |
| Frontend | Streamlit |
| UI Styling | Custom CSS |
| Caching | Pickle, Parquet, NPZ |
| Dataset | Retailrocket E-commerce Dataset |

---

##  Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harshita-bhatnagar/HYBRIX---Adaptive-Hybrid-Product-Recommendation-Engine.git
```

```bash
cd HYBRIX---Adaptive-Hybrid-Product-Recommendation-Engine
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

Backend dependencies:

```bash
pip install -r src/backend/requirements.txt
```

Frontend dependencies:

```bash
pip install -r src/frontend/requirements.txt
```

### 4. Add the dataset

Place the Retailrocket dataset files inside:

```text
data/
```

The pipeline expects the interaction and metadata files used by the preprocessing module, including:

```text
events.csv
item_properties_part1.csv
item_properties_part2.csv
category_tree.csv
```

> The raw dataset and large generated cache files are intentionally not included in this repository because of their size.

---

##  Running the Backend

The backend uses plain Python imports and should be executed from the backend directory.

```bash
cd src/backend
python main.py
```

The production entry point builds the recommendation pipeline and generates Top-N recommendations for a sample user.

---

##  Running HYBRIX

From the frontend directory:

```bash
cd src/frontend
streamlit run app.py
```

The first load may take several minutes because the pipeline processes the large Retailrocket dataset and builds the required model/data objects.

---

##  Running Individual Modules

### Exploratory Data Analysis

```bash
cd src/backend
python eda.py
```

### Preprocessing

```bash
python preprocessing.py
```

### Collaborative Filtering

```bash
python cf_model.py
```

### Content-Based Filtering

```bash
python cbf_model.py
```

### Hybrid Recommendation

```bash
python hybrid.py
```

### Evaluation

```bash
python evaluate.py
```

---

##  Current Implementation Status

### Phase 1 — Implemented

- [x] Retailrocket dataset integration
- [x] Exploratory data analysis
- [x] Data preprocessing
- [x] Implicit feedback weighting
- [x] User-item interaction matrix
- [x] SVD Collaborative Filtering
- [x] TF-IDF Content-Based Filtering
- [x] Cosine similarity recommendations
- [x] Adaptive hybrid score combination
- [x] Ranking-based evaluation
- [x] Streamlit frontend
- [x] Recommendation explanations
- [x] Dataset/statistics dashboard
- [x] End-to-end pipeline execution
- [x] Code-level audit

---

##  Known Limitations & Audit Findings

A code-level audit of the complete backend and frontend identified two important issues.

### 1. Evaluation Cache Leakage

The on-disk CF cache is currently keyed by file path rather than the dataset/split used to create it.

As a result, the evaluation pipeline may load a CF model trained on the full dataset instead of the intended training split.

Therefore, the currently reported Precision@10 improvement should **not yet be treated as a verified final benchmark**.

### 2. User History Filtering

The current CF recommendation function does not exclude products that a user has already interacted with.

CBF and the popularity baseline do perform this filtering.

This creates an inconsistency in the current hybrid-vs-baseline evaluation and should be fixed before reporting final effectiveness numbers.

### 3. Computational Cost

Some recommendation operations currently score a large product catalog per user.

Future optimization can include:

- Candidate restriction
- Batch scoring
- Approximate nearest-neighbor search
- More efficient similarity retrieval

---

##  Future Scope

HYBRIX is designed to evolve into a broader seven-layer recommendation architecture.

### 1. Cold Start Handler

A dedicated module can route:

- New users → demographic/popularity-based recommendations
- New products → content-based recommendations

This directly addresses the cold-start problem.

### 2. Diversity-Aware Re-Ranking

A re-ranking layer can balance personalization with catalog diversity and reduce popularity bias.

### 3. Explainable Recommendations

Future versions can integrate:

- SHAP
- LIME

to provide more formal model-level explanations.

### 4. Semantic Content Representations

The current TF-IDF representation can be replaced or enhanced using sentence-transformer embeddings such as:

```text
all-MiniLM-L6-v2
```

This would allow the content-based component to capture semantic relationships rather than only token overlap.

### 5. Performance Optimization

The recommendation pipeline can be optimized using:

- Candidate generation
- Vectorized scoring
- Batch processing
- Approximate nearest-neighbor retrieval

---

##  Research Motivation

The project was motivated by three major challenges identified from recent recommender-system literature:

1. **Cold Start & Data Sparsity**
2. **Lack of Explainability & User Trust**
3. **Popularity Bias & Recommendation Diversity**

The current implementation primarily addresses data sparsity through the adaptive CF + CBF architecture.

Future versions will address cold start, diversity, popularity bias and explainability more explicitly.

---

##  Research Foundation

The system design was informed by research published during **2024–2025** covering:

- Product recommendation systems
- Collaborative filtering
- Hybrid recommendation systems
- Cold-start problems
- Explainability
- E-commerce personalization
- Recommendation diversity

The complete literature review and technical implementation documentation are maintained separately as part of the project documentation.

---

##  Author

**Harshita Bhatnagar**

B.Tech — Computer Science & Engineering  
UPES, Dehradun

**Bhavya Singh**

B.Tech — Computer Science & Engineering  
UPES, Dehradun

---

## ⭐ Project

**HYBRIX — Adaptive Hybrid Product Recommendation Engine**

Built as part of an **IBM Summer Internship Project**.

---
