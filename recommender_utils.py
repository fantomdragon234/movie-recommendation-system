# recommender_utils.py
import os
import numpy as np
import pandas as pd
import joblib
from typing import List, Tuple, Dict, Union
import random

# Optional fuzzy match
try:
    from rapidfuzz import process as rproc, fuzz as rfuzz
except Exception:
    rproc = None
    rfuzz = None


# ----------------------------
# 1) Load Movie Metadata
# ----------------------------
def load_movies(csv_path="movielens/ml-latest-small/movies.csv"):
    if not os.path.exists(csv_path):
        print("Warning: movies CSV not found. Returning empty DataFrame.")
        return pd.DataFrame(columns=["movieId", "title", "genres"])

    try:
        return pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
    except Exception:
        # some systems have weird encoding
        return pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip")


# ----------------------------
# 2) Load Saved Models
# ----------------------------
def load_models(models_dir="models"):
    models = {
        "movies_df": None,
        "tfidf_vectorizer": None,
        "tfidf_matrix": None,
        "explicit_svd": None,
        "svd_item_latent": None,
        "implicit_als": None
    }

    movies_path = "movielens/ml-latest-small/movies.csv"
    models["movies_df"] = load_movies(movies_path)

    # Load TF-IDF vectorizer + matrix
    tv_path = os.path.join(models_dir, "tfidf_vectorizer.joblib")
    tm_path = os.path.join(models_dir, "tfidf_matrix.joblib")
    if os.path.exists(tv_path):
        models["tfidf_vectorizer"] = joblib.load(tv_path)
    if os.path.exists(tm_path):
        models["tfidf_matrix"] = joblib.load(tm_path)

    # Load explicit SVD item latent matrix
    sl_path = os.path.join(models_dir, "svd_item_latent.joblib")
    if os.path.exists(sl_path):
        models["svd_item_latent"] = joblib.load(sl_path)

    # Load explicit SVD model
    svd_path = os.path.join(models_dir, "explicit_svd.joblib")
    if os.path.exists(svd_path):
        models["explicit_svd"] = joblib.load(svd_path)

    # Load ALS item-user matrix (optional)
    als_path = os.path.join(models_dir, "implicit_als.joblib")
    if os.path.exists(als_path):
        models["implicit_als"] = joblib.load(als_path)

    print("\nLoaded artifacts summary:")
    print(" - movies rows:", 0 if models["movies_df"] is None else len(models["movies_df"]))
    print(" - explicit model:", "YES" if models["explicit_svd"] is not None else "NO")
    print(" - implicit model:", "YES" if models["implicit_als"] is not None else "NO")
    print(" - tfidf vect:", "YES" if models["tfidf_vectorizer"] is not None else "NO")
    print(" - tfidf matrix:", "YES" if models["tfidf_matrix"] is not None else "NO")

    return models


# ----------------------------
# Helper – parse input movies
# ----------------------------
def _parse_input_movies(movies_input):
    if movies_input is None:
        return []
    if isinstance(movies_input, list):
        return [m.strip() for m in movies_input if m.strip()]
    return [m.strip() for m in str(movies_input).split(",") if m.strip()]


# ----------------------------
# 3) Main Recommend Function
# ----------------------------
def recommend_movies(models: dict,
                     movies_input: Union[str, List[str]],
                     n_recs: int = 10,
                     weights: Tuple[float, float] = (0.6, 0.4)):

    movies_df = models.get("movies_df")
    tfidf_vect = models.get("tfidf_vectorizer")
    tfidf_mat = models.get("tfidf_matrix")
    svd_item_latent = models.get("svd_item_latent")

    liked = _parse_input_movies(movies_input)
    out = []

    # If no dataset → fallback
    if movies_df is None or len(movies_df) == 0:
        for i in range(n_recs):
            out.append({"title": f"Placeholder Movie {i+1}", "movieId": -1})
        return "Dataset missing → showing placeholder recommendations.", out

    # ------------------------
    # Fuzzy or substring match to find movieIds
    # ------------------------
    candidate_ids = []
    for q in liked:
        found = None

        # fuzzy
        if rproc is not None:
            titles = movies_df["title"].astype(str).tolist()
            match = rproc.extractOne(q, titles, scorer=rfuzz.QRatio)
            if match and match[1] >= 60:
                match_title = match[0]
                found = movies_df[movies_df["title"] == match_title].iloc[0]["movieId"]

        # fallback substring
        if found is None:
            sub = movies_df[movies_df["title"].str.contains(q, case=False, na=False)]
            if len(sub) > 0:
                found = sub.iloc[0]["movieId"]

        if found is not None:
            candidate_ids.append(int(found))

    # ------------------------
    # 4) TF-IDF Content Recommendation
    # ------------------------
    if tfidf_mat is not None and tfidf_vect is not None and candidate_ids:
        try:
            from scipy import sparse
            id_to_idx = {int(mid): i for i, mid in enumerate(movies_df["movieId"].astype(int))}

            cand_idx = [id_to_idx[mid] for mid in candidate_ids if mid in id_to_idx]
            if cand_idx:
                cand_vecs = tfidf_mat[cand_idx]
                mean_vec = cand_vecs.mean(axis=0)

                # cosine-like similarity
                sim = (tfidf_mat @ mean_vec.T)
                sim = sim.A.flatten() if hasattr(sim, "A") else sim.flatten()

                ranked = list(enumerate(sim))
                ranked.sort(key=lambda x: x[1], reverse=True)

                picks = []
                skip = set(candidate_ids)
                for idx, score in ranked:
                    mid = int(movies_df.iloc[idx]["movieId"])
                    if mid in skip:
                        continue
                    picks.append((mid, float(score)))
                    if len(picks) >= n_recs:
                        break

                for mid, s in picks:
                    row = movies_df[movies_df["movieId"] == mid].iloc[0]
                    out.append({
                        "title": row["title"],
                        "movieId": mid,
                        "score": s,
                        "method": "content"
                    })

                return "Content-based recommendations", out
        except Exception:
            pass

    # ------------------------
    # 5) SVD latent similarity (explicit)
    # ------------------------
    if svd_item_latent is not None and candidate_ids:
        try:
            id_to_idx = {int(mid): i for i, mid in enumerate(movies_df["movieId"].astype(int))}
            cand_idx = [id_to_idx[mid] for mid in candidate_ids if mid in id_to_idx]

            if cand_idx:
                mean_vec = np.mean(svd_item_latent[cand_idx], axis=0)
                scores = svd_item_latent @ mean_vec
                ranked = list(enumerate(scores))
                ranked.sort(key=lambda x: x[1], reverse=True)

                picks = []
                skip = set(candidate_ids)
                for idx, score in ranked:
                    mid = int(movies_df.iloc[idx]["movieId"])
                    if mid in skip:
                        continue
                    picks.append((mid, float(score)))
                    if len(picks) >= n_recs:
                        break

                for mid, s in picks:
                    row = movies_df[movies_df["movieId"] == mid].iloc[0]
                    out.append({
                        "title": row["title"],
                        "movieId": mid,
                        "score": s,
                        "method": "svd"
                    })

                return "SVD-latent recommendations", out
        except Exception:
            pass

    # ------------------------
    # 6) FINAL FALLBACK: top movies
    # ------------------------
    picks = movies_df.sample(n=min(n_recs, len(movies_df)))
    for _, row in picks.iterrows():
        out.append({"title": row["title"], "movieId": int(row["movieId"]), "score": None})

    return "Fallback random recommendations", out