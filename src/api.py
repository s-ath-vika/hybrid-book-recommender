from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.recommender import HybridBookRecommender

app = FastAPI(title="Hybrid Book Recommender API", version="1.0.0")
engine = HybridBookRecommender()

class HybridRequest(BaseModel):
    user_id: int = Field(..., ge=1, le=53424, description="Goodbooks User ID")
    vibe_query: str = Field(default="", description="Optional natural language mood or trope description")
    top_k: int = Field(default=8, ge=1, le=25)

@app.get("/health")
def health_check():
    return {"status": "healthy", "indexed_books": engine.index.ntotal}

@app.post("/recommend/hybrid")
def get_hybrid_recommendations(req: HybridRequest):
    try:
        df = engine.recommend_hybrid(
            user_id=req.user_id,
            vibe_query=req.vibe_query,
            top_k=req.top_k
        )
        return {"user_id": req.user_id, "recommendations": df.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))