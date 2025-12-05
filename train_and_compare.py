# train_and_compare_graphs.py
"""
Train & compare 4 methods and save comparison graphs:
 - baseline (global mean)
 - content-only (TF-IDF + user profile)
 - svd-mf (low-rank MF via svds -> user & item latents)
 - hybrid (weighted average of svd + content)

Saves:
  figures/rmse_comparison.png
  figures/svd_energy.png
  figures/recs_comparison_sample.csv

Run:
  python train_and_compare_graphs.py
"""

import os
import math
from collections import defaultdict
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------- paths ----------
DATA_DIR = "movielens"
MOVIES_CSV = os.path.join(DATA_DIR, "movies.csv")
RATINGS_CSV = os.path.join(DATA_DIR, "ratings.csv")
FIG_DIR = "figures"
MODEL_DIR = "models"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------- utilities ----------
def load_data(movies_path=MOVIES_CSV, ratings_path=RATINGS_CSV):
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    # ensure integer ids
    movies['movieId'] = movies['movieId'].astype(int)
    ratings['movieId'] = ratings['movieId'].astype(int)
    ratings['userId'] = ratings['userId'].astype(int)
    return movies, ratings

def per_user_holdout(ratings_df: pd.DataFrame, seed=42):
    """Return train_df, test_df with one rating per user reserved for test (if user has >=2 ratings)."""
    rng = np.random.RandomState(seed)
    keep_train_idx = []
    test_idx = []
    grouped = ratings_df.groupby('userId').indices
    for u, idxs in grouped.items():
        if len(idxs) >= 2:
            idx_list = list(idxs)
            pick = rng.choice(idx_list)
            test_idx.append(pick)
            for i in idx_list:
                if i != pick:
                    keep_train_idx.append(i)
        else:
            # if user has only one rating, keep it in train (can't evaluate)
            for i in idxs:
                keep_train_idx.append(i)
    train = ratings_df.loc[keep_train_idx].reset_index(drop=True)
    test = ratings_df.loc[test_idx].reset_index(drop=True)
    return train, test

# ---------- baseline ----------
def baseline_predict(_, __, global_mean):
    # ignore inputs, just return global mean
    return global_mean

# ---------- content model ----------
def build_tfidf(movies_df: pd.DataFrame):
    # create a text field: title + (genres)
    texts = (movies_df['title'].fillna('') + ' ' + movies_df.get('genres', '').fillna('')).values
    vect = TfidfVectorizer(max_features=20000, stop_words='english')
    X = vect.fit_transform(texts)
    return vect, X

def build_user_profiles(train_df: pd.DataFrame, movies_df: pd.DataFrame, tfidf_matrix):
    """
    Build user profile vector as weighted average of item TF-IDF vectors,
    weights = rating - global_mean (centering helps).
    Returns dict userId -> vector (dense).
    """
    # mapping movieId -> row in movies_df
    movieId_to_idx = {int(m): i for i, m in enumerate(movies_df['movieId'].astype(int).values)}
    # center ratings
    global_mean = train_df['rating'].mean()
    n_items, n_feats = tfidf_matrix.shape
    user_vecs = {}
    grouped = train_df.groupby('userId')
    for u, g in grouped:
        rows = []
        weights = []
        for _, r in g.iterrows():
            mid = int(r['movieId'])
            if mid in movieId_to_idx:
                idx = movieId_to_idx[mid]
                rows.append(idx)
                weights.append(float(r['rating']) - global_mean)
        if len(rows) == 0:
            user_vecs[u] = np.zeros(n_feats)
        else:
            mat = tfidf_matrix[rows]
            w = np.array(weights)[:, None]
            # weighted average in sparse: (w.T @ mat).toarray() / sum(abs(w))
            try:
                agg = (w.T @ mat).A1  # (1, n_feats) -> flatten
            except Exception:
                # fallback slower:
                agg = (mat.toarray().T * w.ravel()).sum(axis=1)
            denom = np.sum(np.abs(weights)) + 1e-9
            user_vecs[u] = agg / denom
    return user_vecs

def content_predict(user_vec, item_vec):
    # cosine similarity (user_vec and item_vec dense)
    if np.linalg.norm(user_vec) < 1e-9 or np.linalg.norm(item_vec) < 1e-9:
        return None
    sim = np.dot(user_vec, item_vec) / (np.linalg.norm(user_vec) * np.linalg.norm(item_vec))
    return float(sim)

# ---------- SVD MF ----------
def build_interaction_matrix(train_df: pd.DataFrame, movies_df: pd.DataFrame):
    """Return item_user_matrix (items x users), mapping dicts and global mean"""
    user_ids = np.sort(train_df['userId'].unique())
    movie_ids = np.sort(movies_df['movieId'].unique())
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    movie_to_idx = {m: i for i, m in enumerate(movie_ids)}
    n_users = len(user_ids)
    n_items = len(movie_ids)
    rows, cols, vals = [], [], []
    for _, r in train_df.iterrows():
        u, m, rating = int(r['userId']), int(r['movieId']), float(r['rating'])
        if m in movie_to_idx and u in user_to_idx:
            rows.append(movie_to_idx[m])  # item row
            cols.append(user_to_idx[u])   # user col
            vals.append(rating)
    mat = csr_matrix((vals, (rows, cols)), shape=(n_items, n_users), dtype=float)
    return mat, user_to_idx, movie_to_idx

def compute_svd_factors(item_user_mat: csr_matrix, k=64):
    """Center matrix, run svds, return user_latents (n_users,k), item_latents (n_items,k), mu"""
    # convert to dense centering per-existing nonzeros: subtract global mean
    data = item_user_mat.data
    mu = data.mean() if data.size > 0 else 0.0
    centered = item_user_mat.copy()
    centered.data = centered.data - mu
    # compute svds
    u, s, vt = svds(centered, k=k)
    # svds returns ascending singular values; sort descending
    idx = np.argsort(s)[::-1]
    s = s[idx]
    u = u[:, idx]
    vt = vt[idx, :]
    # form latents (user/item)
    sqrt_s = np.sqrt(s)
    item_latents = u * sqrt_s[np.newaxis, :]
    user_latents = vt.T * sqrt_s[np.newaxis, :]
    return user_latents, item_latents, s, mu

def svd_predict(user_latents, item_latents, u_idx, i_idx, mu):
    if u_idx is None or i_idx is None:
        return None
    u = user_latents[u_idx]
    v = item_latents[i_idx]
    return float(mu + np.dot(u, v))

# ---------- evaluation helpers ----------
def compute_rmse_for_method(test_df, predict_fn):
    y_true = []
    y_pred = []
    for _, row in test_df.iterrows():
        pred = predict_fn(row)
        if pred is None:
            continue
        y_true.append(float(row['rating']))
        y_pred.append(float(pred))
    if len(y_true) == 0:
        return None
    return math.sqrt(mean_squared_error(y_true, y_pred))

# ---------- main flow ----------
def main():
    print("Loading data...")
    movies, ratings = load_data()
    print("Movies:", movies.shape[0], " Ratings:", ratings.shape[0])

    print("Train/test split (per-user holdout)...")
    train_df, test_df = per_user_holdout(ratings)
    print("Train:", len(train_df), " Test:", len(test_df))

    # baseline global mean
    global_mean = train_df['rating'].mean()

    # 1) Baseline predictor function
    def baseline_fn(row):
        return baseline_predict(None, None, global_mean)

    # 2) Content model
    print("Building TF-IDF...")
    vect, tfidf_matrix = build_tfidf(movies)
    # Dense item vectors for prediction convenience (may be large but ml-latest-small is ok)
    item_vecs_dense = tfidf_matrix.toarray()
    print("TF-IDF shape:", tfidf_matrix.shape)

    print("Building user profiles (content)...")
    user_profiles = build_user_profiles(train_df, movies, tfidf_matrix)

    # content prediction wrapper: returns predicted rating scaled to [min,max] using mean + sim
    rating_min, rating_max = train_df['rating'].min(), train_df['rating'].max()
    def content_fn(row):
        u = int(row['userId'])
        m = int(row['movieId'])
        if u not in user_profiles:
            return None
        if m not in set(movies['movieId'].astype(int).values):
            return None
        # find item index in movies DF
        try:
            i = int(movies.index[movies['movieId'].astype(int) == m][0])
        except Exception:
            return None
        user_v = user_profiles[u]
        item_v = item_vecs_dense[i]
        sim = content_predict(user_v, item_v)
        if sim is None:
            return None
        # map sim (-1..1) roughly to rating range: use (sim+1)/2 scale
        mapped = global_mean + (sim * (rating_max - rating_min) / 2.0)
        # clamp
        mapped = max(rating_min, min(rating_max, mapped))
        return mapped

    # 3) SVD MF
    print("Building item-user matrix and computing SVD (mf)...")
    item_user_mat, user_to_idx, movie_to_idx = build_interaction_matrix(train_df, movies)
    print("Interaction matrix shape:", item_user_mat.shape)
    # choose k small-ish
    k = 64 if min(item_user_mat.shape) > 64 else min(item_user_mat.shape)-1
    if k < 2:
        k = 2
    user_latents, item_latents, sing_vals, mu = compute_svd_factors(item_user_mat, k=k)
    print("SVD item_features shape:", item_latents.shape)
    print("SVD components shape:", (len(sing_vals),))

    # map test rows to indices for SVD predict
    def svd_fn(row):
        u = int(row['userId'])
        m = int(row['movieId'])
        u_idx = user_to_idx.get(u, None)
        i_idx = movie_to_idx.get(m, None)
        if u_idx is None or i_idx is None:
            return None
        return svd_predict(user_latents, item_latents, u_idx, i_idx, mu)

    # 4) Hybrid (weighted)
    svd_w = 0.6
    content_w = 0.4
    def hybrid_fn(row):
        p1 = svd_fn(row)
        p2 = content_fn(row)
        if p1 is None and p2 is None:
            return None
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        return svd_w * p1 + content_w * p2

    # Evaluate RMSEs
    print("Evaluating methods (this may take a moment)...")
    baseline_rmse = compute_rmse_for_method(test_df, baseline_fn)
    content_rmse = compute_rmse_for_method(test_df, content_fn)
    svd_rmse = compute_rmse_for_method(test_df, svd_fn)
    hybrid_rmse = compute_rmse_for_method(test_df, hybrid_fn)

    print("RMSEs:")
    print("  baseline_rmse: {:.4f}".format(baseline_rmse if baseline_rmse is not None else float('nan')))
    print("  content_rmse: {:.4f}".format(content_rmse if content_rmse is not None else float('nan')))
    print("  svd_rmse: {:.4f}".format(svd_rmse if svd_rmse is not None else float('nan')))
    print("  hybrid_rmse: {:.4f}".format(hybrid_rmse if hybrid_rmse is not None else float('nan')))

    # ---------- Save RMSE comparison plot ----------
    labels = ["baseline", "content", "svd", "hybrid"]
    vals = [baseline_rmse or 0.0, content_rmse or 0.0, svd_rmse or 0.0, hybrid_rmse or 0.0]
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(labels, vals)
    ax.set_ylabel("RMSE (lower = better)")
    ax.set_title("RMSE comparison")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha='center')
    fig.tight_layout()
    rmse_out = os.path.join(FIG_DIR, "rmse_comparison.png")
    fig.savefig(rmse_out, dpi=150)
    plt.close(fig)
    print("Saved RMSE comparison to", rmse_out)

    # ---------- Save SVD energy ----------
    # Use singular values from svds
    energies = (sing_vals**2)
    energies = energies / (energies.max() + 1e-12)
    dims = np.arange(1, len(energies)+1)
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(dims, energies, marker='o')
    ax.set_xlabel("Latent dimension")
    ax.set_ylabel("Normalized energy")
    ax.set_title("SVD item-latent energy (first dims)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    svd_out = os.path.join(FIG_DIR, "svd_energy.png")
    fig.savefig(svd_out, dpi=150)
    plt.close(fig)
    print("Saved SVD energy to", svd_out)

    # ---------- save sample recommendations for one test user ----------
    # build simple recommend function: given user u, score all items (svd+content blend) and output top 5
    movieId_list = movies['movieId'].astype(int).tolist()
    movie_idx_map = {m: idx for idx, m in enumerate(movieId_list)}
    def recommend_for_user(u, topk=5):
        u_profile = user_profiles.get(u, None)
        scores = []
        for idx, m in enumerate(movieId_list):
            # construct a fake row for svd
            row = {'userId': u, 'movieId': m, 'rating': 0.0}
            s1 = svd_fn(row)
            s2 = None
            if u_profile is not None:
                s2 = content_predict(u_profile, item_vecs_dense[idx])
            # combine: fallback order
            if s1 is None and s2 is None:
                continue
            if s1 is None:
                final = s2
            elif s2 is None:
                final = s1
            else:
                final = svd_w * s1 + content_w * (global_mean + (s2 * (rating_max - rating_min) / 2.0))
            scores.append((m, final))
        # sort by score desc
        scores = sorted([s for s in scores if s[1] is not None], key=lambda x: x[1], reverse=True)
        top = scores[:topk]
        # augment with title
        out = []
        for mid, sc in top:
            title = movies.loc[movies['movieId'] == mid, 'title'].values[0]
            out.append({'movieId': int(mid), 'title': title, 'score': float(sc)})
        return out

    # choose a test user (one from test_df) to demonstrate
    sample_user = None
    if len(test_df) > 0:
        sample_user = int(test_df.iloc[0]['userId'])
    else:
        sample_user = int(train_df.iloc[0]['userId'])

    recs = recommend_for_user(sample_user, topk=10)
    recs_df = pd.DataFrame(recs)
    recs_csv = os.path.join(FIG_DIR, "recs_comparison_sample.csv")
    recs_df.to_csv(recs_csv, index=False)
    print("Saved sample top-10 recommendations (user {}) to {}".format(sample_user, recs_csv))

    print("Done.")

if __name__ == "__main__":
    main()