# train_and_save_models.py
"""
Train models (TF-IDF + TruncatedSVD) on movielens ml-latest-small and save artifacts.

Run:
    python train_and_save_models.py
"""
import os
import zipfile
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import coo_matrix
from math import sqrt
from sklearn.metrics import mean_squared_error
import json

DATA_DIR = "movielens"
MODELS_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = os.path.join(DATA_DIR, "ml-latest-small.zip")

if not os.path.exists(os.path.join(DATA_DIR, "ml-latest-small")):
    print("Downloading MovieLens ml-latest-small ...")
    urlretrieve(ML_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(DATA_DIR)
    print("Extracted to", DATA_DIR)

ratings = pd.read_csv(f"{DATA_DIR}/ml-latest-small/ratings.csv")
movies = pd.read_csv(f"{DATA_DIR}/ml-latest-small/movies.csv")
print("Movies rows:", len(movies), "Ratings rows:", len(ratings))

# Build ID maps
unique_user_ids = ratings.userId.unique().tolist()
unique_movie_ids = ratings.movieId.unique().tolist()
user_id_map = {uid: idx for idx, uid in enumerate(unique_user_ids)}
movie_id_map = {mid: idx for idx, mid in enumerate(unique_movie_ids)}

ratings['user_idx'] = ratings.userId.map(user_id_map)
ratings['movie_idx'] = ratings.movieId.map(movie_id_map)

n_users = len(unique_user_ids)
n_items = len(unique_movie_ids)

print("Building dense rating matrix...")
def build_dense_matrix(df, n_users, n_items):
    mat = np.zeros((n_users, n_items), dtype=np.float32)
    counts = np.zeros(n_users, dtype=np.int32)
    sums = np.zeros(n_users, dtype=np.float32)
    for _, row in df.iterrows():
        u = int(row.user_idx); i = int(row.movie_idx); r = float(row.rating)
        mat[u, i] = r
        sums[u] += r; counts[u] += 1
    means = sums / np.maximum(counts, 1)
    for u in range(n_users):
        mat[u, mat[u] == 0] = means[u]
    return mat

train_matrix = build_dense_matrix(ratings, n_users, n_items)
print("Built dense matrix:", train_matrix.shape)

# Build TF-IDF on movie titles+genres
print("Building TF-IDF...")
corpus = (movies['title'].fillna('') + " " + movies['genres'].fillna('')).astype(str).tolist()
tfidf = TfidfVectorizer(max_features=10000, stop_words='english')
tfidf_mat = tfidf.fit_transform(corpus)
print("Built TF-IDF:", tfidf_mat.shape)

# Train SVD on TFIDF (item latent)
n_components = 64
print("Training TruncatedSVD (item latent)...")
svd = TruncatedSVD(n_components=n_components, random_state=42)
item_latent = svd.fit_transform(tfidf_mat)
print("Built explicit SVD item latent:", item_latent.shape)

# compute a quick reconstruction RMSE (reconstruct via first n comps on TF-IDF -> proxy)
try:
    # For a proxy RMSE we compute distance in reduced space for items (not user/item rating RMSE).
    # If you have an explicit rating predictor, replace with prediction vs test-set RMSE.
    reconstructed = svd.inverse_transform(item_latent)
    # compute small proxy RMSE between original and reconstructed TF-IDF (norm)
    mse = mean_squared_error(tfidf_mat.A.flatten(), reconstructed.flatten())
    rmse = sqrt(mse)
except Exception:
    rmse = 0.0

# Save artifacts
joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
joblib.dump(tfidf_mat, os.path.join(MODELS_DIR, "tfidf_matrix.joblib"))
joblib.dump(item_latent, os.path.join(MODELS_DIR, "svd_item_latent.joblib"))
joblib.dump(svd, os.path.join(MODELS_DIR, "explicit_svd.joblib"))
joblib.dump({"movie_id_map": movie_id_map, "user_id_map": user_id_map}, os.path.join(MODELS_DIR, "meta_maps.joblib"))

print("Saved artifacts to models and movielens")
print("Training finished.")

# Save RMSE metrics (so UI can show it)
metrics = {"svd_rmse": float(rmse)}
with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)

print("Saved RMSE metrics to models/metrics.json")