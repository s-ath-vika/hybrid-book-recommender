import streamlit as st
from src.recommender import HybridBookRecommender

st.set_page_config(page_title="Hybrid Book Recommender", layout="wide")

@st.cache_resource
def load_engine():
    return HybridBookRecommender()

engine = load_engine()

st.title("Hybrid Cold-Start Semantic & Collaborative Recommender")
st.caption("Powered by Sentence-Transformers (all-MiniLM-L6-v2), FAISS Vector Search, and Truncated SVD")

mode = st.radio("Select Discovery Mode:", ["Cold-Start Vibe Search (New User)", "Hybrid Personalized User (Existing User)"])

if mode == "Cold-Start Vibe Search (New User)":
    query = st.text_input("Describe the vibe, plot, or tropes you want:", "found family heist in a gritty fantasy city with morally grey characters")
    if st.button("Find Books"):
        recs = engine.recommend_by_prompt(query, top_k=8)
        for _, row in recs.iterrows():
            with st.container(border=True):
                st.subheader(f"{row['title']} — {row['authors']}")
                st.write(f"**Avg Rating:** {row['average_rating']} ⭐ | **Similarity Score:** `{row['hybrid_score']:.3f}`")
                st.caption(f"Top Tropes/Tags: {row['tag_name']}")

else:
    col1, col2 = st.columns([1, 2])
    with col1:
        user_id = st.number_input("Enter Goodbooks User ID (1 - 53424):", min_value=1, max_value=53424, value=42)
    with col2:
        vibe = st.text_input("Optional Mood/Vibe Filter:", "dystopian rebellion and slow burn romance")

    if st.button("Generate Hybrid Recommendations"):
        recs = engine.recommend_hybrid(user_id=user_id, vibe_query=vibe, top_k=8)
        for _, row in recs.iterrows():
            with st.container(border=True):
                st.subheader(f"{row['title']} — {row['authors']}")
                st.write(f"**Hybrid Score:** `{row['hybrid_score']:.3f}` | **{row['explanation']}**")
                st.caption(f"Top Tropes/Tags: {row['tag_name']}")