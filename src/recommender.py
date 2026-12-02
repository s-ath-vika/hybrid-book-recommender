import pickle
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

class HybridBookRecommender:
    def __init__(self):
        self.books = pd.read_parquet("artifacts/books_clean.parquet")
        self.index = faiss.read_index("artifacts/books_faiss.index")
        self.embeddings = np.load("artifacts/book_embeddings.npy")
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

        with open("artifacts/svd_model.pkl", "rb") as f:
            self.svd = pickle.load(f)

    def _min_max_norm(self, arr: np.ndarray) -> np.ndarray:
        min_v, max_v = arr.min(), arr.max()
        if max_v - min_v < 1e-8:
            return np.zeros_like(arr)
        return (arr - min_v) / (max_v - min_v)

    def recommend_by_prompt(self, query: str, top_k: int = 10) -> pd.DataFrame:
        """Pure semantic search for cold-start users or vibe-based queries."""
        q_vec = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_vec, top_k)

        results = self.books.iloc[indices[0]].copy()
        results["hybrid_score"] = scores[0]
        results["explanation"] = "Matched semantic themes & tropes"
        return results[["book_id", "title", "authors", "average_rating", "tag_name", "hybrid_score", "explanation"]]

    def recommend_hybrid(self, user_id: int, vibe_query: str = "", top_k: int = 10) -> pd.DataFrame:
        """Two-stage Retrieve & Re-Rank: respects explicit query intent while personalizing."""
        u_idx = self.svd["user_to_idx"].get(user_id)
        rating_count = self.svd["user_rating_counts"].get(user_id, 0)

        # Compute SVD scores across all books if user exists
        if u_idx is not None and rating_count > 0:
            user_vec = self.svd["U"][u_idx] @ self.svd["sigma"]
            svd_raw = (user_vec @ self.svd["Vt"]) + self.svd["user_means"][u_idx]
            svd_norm = self._min_max_norm(svd_raw)
        else:
            svd_norm = np.zeros(len(self.books), dtype="float32")

        # CASE A: User typed an explicit search query (Out-of-distribution / Intent search)
        if vibe_query.strip():
            # Stage 1: Retrieve top 50 semantically relevant candidates via FAISS
            q_vec = self.encoder.encode([vibe_query], normalize_embeddings=True).astype("float32")
            candidate_k = min(50, len(self.books))
            sem_scores, candidate_indices = self.index.search(q_vec, candidate_k)
            sem_scores = sem_scores[0]
            candidate_indices = candidate_indices[0]

            # Stage 2: Re-rank ONLY those 50 candidates using a lighter personalization weight (max 0.30)
            alpha = min(0.30, (rating_count / 20.0) * 0.30) if u_idx is not None else 0.0
            cand_svd = svd_norm[candidate_indices]
            blended_cand_scores = (alpha * cand_svd) + ((1.0 - alpha) * sem_scores)

            # Sort the 50 candidates by their new blended score
            ranked_order = np.argsort(blended_cand_scores)[::-1][:top_k]
            final_indices = candidate_indices[ranked_order]
            final_scores = blended_cand_scores[ranked_order]
            explanation = f"Query-First Re-Ranking ({int((1-alpha)*100)}% Query Match + {int(alpha*100)}% Personal Taste)"

        # CASE B: Pure homepage feed (No query typed -> rely heavily on user history)
        else:
            alpha = min(0.85, (rating_count / 20.0) * 0.85) if u_idx is not None else 0.0
            pop_norm = self._min_max_norm(self.books["average_rating"].values)
            final_scores_all = (alpha * svd_norm) + ((1.0 - alpha) * pop_norm)

            final_indices = np.argsort(final_scores_all)[::-1][:top_k]
            final_scores = final_scores_all[final_indices]
            explanation = (
                f"Personalized Feed ({int(alpha*100)}% Collaborative + {int((1-alpha)*100)}% Quality Baseline)"
                if alpha > 0 else "Cold-Start Popularity Baseline"
            )

        results = self.books.iloc[final_indices].copy()
        results["hybrid_score"] = final_scores
        results["explanation"] = explanation
        return results[["book_id", "title", "authors", "average_rating", "tag_name", "hybrid_score", "explanation"]]