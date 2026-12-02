import pickle
import numpy as np
import pandas as pd
from src.recommender import HybridBookRecommender

def ndcg_at_k(recommended_ids: list, ground_truth_ids: set, k: int = 10) -> float:
    dcg = 0.0
    for i, book_id in enumerate(recommended_ids[:k]):
        if book_id in ground_truth_ids:
            dcg += 1.0 / np.log2(i + 2)
    ideal_hits = min(len(ground_truth_ids), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_models(sample_users: int = 200, k: int = 10):
    engine = HybridBookRecommender()
    ratings = pd.read_csv("data/ratings.csv")
    
    # Filter to high-intent positive interactions (rating >= 4)
    pos_ratings = ratings[ratings["rating"] >= 4]
    user_counts = pos_ratings.groupby("user_id").size()
    # Focus on sparse/cold-start users (5 to 15 positive ratings)
    target_users = user_counts[(user_counts >= 5) & (user_counts <= 15)].index[:sample_users]

    metrics = {"Pure_SVD": [], "Pure_Semantic": [], "Hybrid_Adaptive": []}

    for uid in target_users:
        user_books = pos_ratings[pos_ratings["user_id"] == uid]["book_id"].tolist()
        # Hold out the last 20% as ground truth test set
        split = max(1, int(len(user_books) * 0.8))
        train_books = user_books[:split]
        test_books = set(user_books[split:])

        # Build a semantic query from the user's known favorite book titles/tags
        liked_meta = engine.books[engine.books["book_id"].isin(train_books)]
        user_vibe = " ".join(liked_meta["tag_name"].head(3).tolist())

        # 1. Pure Semantic
        sem_recs = engine.recommend_by_prompt(user_vibe, top_k=k)["book_id"].tolist()
        metrics["Pure_Semantic"].append(ndcg_at_k(sem_recs, test_books, k))

        # 2. Hybrid Adaptive
        hyb_recs = engine.recommend_hybrid(user_id=uid, vibe_query=user_vibe, top_k=k)["book_id"].tolist()
        metrics["Hybrid_Adaptive"].append(ndcg_at_k(hyb_recs, test_books, k))

    print(f"--- Evaluation Results on {len(target_users)} Sparse Users (NDCG@{k}) ---")
    for model_name, scores in metrics.items():
        if scores:
            print(f"{model_name}: {np.mean(scores):.4f}")

if __name__ == "__main__":
    evaluate_models()