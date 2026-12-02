import os
import pickle
import faiss
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sentence_transformers import SentenceTransformer

os.makedirs("artifacts", exist_ok=True)

def prepare_metadata():
    print("Loading books and tags...")
    books = pd.read_csv("data/books.csv")
    book_tags = pd.read_csv("data/book_tags.csv")
    tags = pd.read_csv("data/tags.csv")

    # Merge tag names and keep top 15 tags per book by count
    merged_tags = book_tags.merge(tags, on="tag_id")
    # Filter out generic tags like 'to-read' or 'currently-reading'
    ignore_tags = {"to-read", "currently-reading", "favorites", "owned", "books-i-own", "kindle"}
    merged_tags = merged_tags[~merged_tags["tag_name"].isin(ignore_tags)]

    top_tags = (
        merged_tags.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
        .groupby("goodreads_book_id")["tag_name"]
        .apply(lambda x: ", ".join(x.head(15).astype(str)))
        .reset_index()
    )

    books = books.merge(top_tags, on="goodreads_book_id", how="left")
    books["tag_name"] = books["tag_name"].fillna("")
    books["authors"] = books["authors"].fillna("Unknown")

    # Create a dense semantic text representation for each book
    books["semantic_text"] = (
        "Title: " + books["title"] +
        " | Author: " + books["authors"] +
        " | Themes & Tropes: " + books["tag_name"]
    )
    return books

def build_faiss_index(books: pd.DataFrame):
    print("Encoding book metadata with SentenceTransformer...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        books["semantic_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True  # L2-normalize so Inner Product == Cosine Similarity
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, "artifacts/books_faiss.index")
    np.save("artifacts/book_embeddings.npy", embeddings)
    print(f"FAISS index saved with {index.ntotal} vectors.")

def train_collaborative_svd(books: pd.DataFrame, k_factors: int = 50):
    print("Loading ratings and training Truncated SVD...")
    ratings = pd.read_csv("data/ratings.csv")

    # Map contiguous indices (0 to N-1) for matrix construction
    user_ids = ratings["user_id"].unique()
    book_ids = books["book_id"].unique()

    user_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    book_to_idx = {bid: i for i, bid in enumerate(book_ids)}
    idx_to_book = {i: bid for bid, i in book_to_idx.items()}

    # Filter ratings to valid books
    ratings = ratings[ratings["book_id"].isin(book_to_idx)].copy()
    ratings["u_idx"] = ratings["user_id"].map(user_to_idx)
    ratings["b_idx"] = ratings["book_id"].map(book_to_idx)

    # Subtract user mean rating (demeaning) to remove user rating bias
    user_means = ratings.groupby("u_idx")["rating"].mean()
    ratings["demeaned_rating"] = ratings["rating"] - ratings["u_idx"].map(user_means)

    R = csr_matrix(
        (ratings["demeaned_rating"].values, (ratings["u_idx"].values, ratings["b_idx"].values)),
        shape=(len(user_ids), len(book_ids))
    )

    U, sigma, Vt = svds(R, k=k_factors)
    sigma_diag = np.diag(sigma)

    # Precompute user rating counts for dynamic cold-start weighting
    user_rating_counts = ratings.groupby("user_id").size().to_dict()

    svd_artifacts = {
        "U": U.astype("float32"),
        "sigma": sigma_diag.astype("float32"),
        "Vt": Vt.astype("float32"),
        "user_means": user_means.to_dict(),
        "user_to_idx": user_to_idx,
        "book_to_idx": book_to_idx,
        "idx_to_book": idx_to_book,
        "user_rating_counts": user_rating_counts,
    }

    with open("artifacts/svd_model.pkl", "wb") as f:
        pickle.dump(svd_artifacts, f)
    books.to_parquet("artifacts/books_clean.parquet", index=False)
    print("SVD artifacts and clean metadata saved.")

if __name__ == "__main__":
    books_df = prepare_metadata()
    build_faiss_index(books_df)
    train_collaborative_svd(books_df)