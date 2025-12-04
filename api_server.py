from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from recommender_utils import load_models, recommend_movies


# --------- FastAPI App ----------
app = FastAPI(title="Movie Recommendation API")

# --------- Load Pretrained Models ----------
models = load_models()


# --------- Request Body Model ----------
class RecommendRequest(BaseModel):
    titles: list[str]
    topN: int = 10
    weights: tuple[float, float] = (0.6, 0.4)


# --------- API Endpoint ----------
@app.post("/recommend")
def recommend(req: RecommendRequest):
    return recommend_movies(models, req.titles, req.topN, req.weights)


# --------- Run Server Manually ----------
if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )