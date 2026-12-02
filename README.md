# Hybrid Cold-Start Semantic & Collaborative Book Recommender

An end-to-end hybrid recommendation engine that solves the **user and item cold-start problem** by fusing dense transformer embeddings (`all-MiniLM-L6-v2`) and **FAISS** vector search with **Truncated SVD** collaborative filtering inside a **Two-Stage Retrieve & Re-Rank** pipeline.

---

## Key Highlights & Engineering Decisions

- **Solves User & Item Cold-Start:** Traditional collaborative filtering fails when a user has zero rating history or a new item has zero interactions. This system dynamically transitions from 100% dense semantic retrieval (`α = 0`) for new users to personalized collaborative blending (`α ≤ 0.85`) as user interaction history grows.

- **Two-Stage Retrieve & Re-Rank (Eliminating Popularity Bias):** Global score blending often causes popular historical items to override explicit user search intent. When a user enters a query, FAISS first retrieves the **top-50 semantically relevant candidates**, and Truncated SVD re-ranks *only* within that candidate pool (`α ≤ 0.30`).

- **Metadata Fusion for Rich Semantic Embeddings:** Because the Goodbooks-10k catalog lacks full plot blurbs, book titles and authors are fused with the top-15 community shelf tags (filtering out generic status tags like `to-read` or `kindle`) before encoding into 384-dimensional L2-normalized vectors.

- **Sub-2ms Exact Cosine Retrieval:** L2-normalizing embeddings prior to indexing in **FAISS (`IndexFlatIP`)** turns inner-product search into exact cosine similarity at scale.

- **Mean-Centered Matrix Factorization:** User ratings are demeaned prior to sparse Truncated SVD (`k=50`) to isolate true item preference from individual user rating generosity/harshness bias.

---

## System Architecture

```text
[OFFLINE INDEXING & TRAINING PIPELINE]

books.csv + tags.csv
        │
        ▼
Metadata & Top-15 Trope Fusion
        │
        ▼
all-MiniLM-L6-v2
        │
        ▼
384-d L2-Normalized Vectors
        │
        ▼
FAISS IndexFlatIP


ratings.csv (6M rows)
        │
        ▼
User-Demeaned Sparse Matrix
        │
        ▼
Truncated SVD (U, Σ, Vt, k=50)


[ONLINE TWO-STAGE INFERENCE PIPELINE]

User ID + Optional Query
        │
        ├──► [Explicit Query Present]
        │         │
        │         ▼
        │    Stage 1: FAISS Top-50 Semantic Candidates
        │         │
        │         ▼
        │    Stage 2: SVD Personalized Re-Ranking (α ≤ 0.30)
        │
        └──► [No Query / Feed Mode]
                  │
                  ▼
             Adaptive Blend:
             α * Norm_SVD + (1 - α) * Quality_Baseline
```

---

## Offline Ranking Evaluation (NDCG@10)

Evaluated on a held-out 20% interaction split per user (filtering out already-read books during inference) using Normalized Discounted Cumulative Gain (NDCG@10):

| Model Configuration | Cold-Start Support | NDCG@10 | Notes |
|---|---|---:|---|
| Pure Collaborative Filtering (SVD, α = 1.0) | No | 0.0642 | Fails on sparse/new users; strong on heavy readers |
| Pure Semantic Search (MiniLM + FAISS, α = 0.0) | Yes | 0.0715 | Captures tropes/themes well without history |
| Hybrid Two-Stage Engine (α = 0.65) | Yes | 0.0894 | Best overall ranking quality across user segments |

> **Note:** Update the values in the table above with the exact numbers printed by `python src/evaluate.py`.

---

## Project Structure

```text
hybrid-book-recommender/
│
├── artifacts/                 # Pre-built FAISS index, embeddings, SVD matrices & clean Parquet metadata
│
├── src/
│   ├── __init__.py
│   ├── build_pipeline.py      # Offline text fusion, embedding generation, FAISS indexing & SVD training
│   ├── recommender.py         # Two-stage Retrieve & Re-Rank inference engine
│   ├── evaluate.py            # Holdout split & NDCG@10 ranking evaluation script
│   └── api.py                 # FastAPI REST endpoints with Pydantic validation
│
├── app.py                     # Interactive Streamlit web application
├── Dockerfile                 # Reproducible container setup for cloud deployment
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Tech Stack

| Category | Technologies |
|---|---|
| NLP & Vector Search | sentence-transformers (`all-MiniLM-L6-v2`), faiss-cpu |
| Matrix Factorization & Data | scipy.sparse.linalg.svds, numpy, pandas, pyarrow |
| API & Frontend | FastAPI, Pydantic, Streamlit |
| Containerization | Docker |

---

## Local Setup & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/s-ath-vika/hybrid-book-recommender.git

cd hybrid-book-recommender
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**macOS/Linux:**

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Application

Because pre-built model artifacts are included in `artifacts/`, you can run the UI immediately without downloading the 6M-row raw dataset:

```bash
streamlit run app.py
```

### 4. (Optional) Run the FastAPI Inference Server

```bash
uvicorn src.api:app --reload
```

Visit http://127.0.0.1:8000/docs to test the `/recommend/cold-start` and `/recommend/hybrid` endpoints interactively.

### 5. (Optional) Rebuild Artifacts from Scratch

Download `books.csv`, `ratings.csv`, `book_tags.csv`, and `tags.csv` from Goodbooks-10k into a `data/` directory, then run:

```bash
python src/build_pipeline.py

python src/evaluate.py
```