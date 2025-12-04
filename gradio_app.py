# gradio_app.py
"""
Gradio app for the Movie Recommendation demo.

Run:
    python gradio_app.py

Requirements:
    - gradio, joblib, pandas, numpy, matplotlib, pillow
    - recommender_utils.py must be in same folder (contains load_models & recommend_movies)
    - models/ should contain artifacts created by train_and_save_models.py
"""

import os
import io
import math
from typing import Tuple, List, Dict, Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO
from math import sqrt
from sklearn.metrics import mean_squared_error

# Gradio
import gradio as gr

# your utilities (assumes recommender_utils.py present)
import recommender_utils as ru

# ---------------------
# Load models once
# ---------------------
MODELS = ru.load_models(models_dir="models")

# Print quick diagnostic summary on startup
print("Loaded MODELS keys:", list(MODELS.keys()))
for k, v in MODELS.items():
    if v is None:
        print(f" - {k}: None")
    else:
        if hasattr(v, "shape"):
            print(f" - {k}: shape={getattr(v,'shape')}")
        elif hasattr(v, "singular_values_"):
            print(f" - {k}: explicit_svd singular_values_ len={len(v.singular_values_)}")
        elif hasattr(v, "explained_variance_ratio_"):
            print(f" - {k}: explicit_svd evr len={len(v.explained_variance_ratio_)}")
        else:
            print(f" - {k}: type={type(v)}")

# If explicit_svd+tfidf_matrix exist but svd_item_latent missing -> compute it
if MODELS.get("svd_item_latent") is None:
    if MODELS.get("explicit_svd") is not None and MODELS.get("tfidf_matrix") is not None:
        try:
            print("Computing svd_item_latent from explicit_svd + tfidf_matrix...")
            explicit_svd = MODELS["explicit_svd"]
            tfidf_matrix = MODELS["tfidf_matrix"]
            # explicit_svd.transform usually returns dense array of shape (n_items, n_components)
            item_latent = explicit_svd.transform(tfidf_matrix)
            MODELS["svd_item_latent"] = np.asarray(item_latent)
            print("Computed svd_item_latent shape:", MODELS["svd_item_latent"].shape)
        except Exception as e:
            print("Failed to compute svd_item_latent:", e)

# ---------------------
# Helpers: pretty formatting
# ---------------------
def format_pretty(recs: List[Dict[str, Any]]) -> str:
    """
    Convert the list of recommendation dicts to a pretty multi-line string.
    Example rec: {"title": "...", "movieId": 123, "score": 0.5, "method": "content"}
    """
    if not recs:
        return "No recommendations available."
    out_lines = []
    for i, r in enumerate(recs, 1):
        t = r.get("title", "Unknown title")
        mid = r.get("movieId", "N/A")
        score = r.get("score", None)
        method = r.get("method", "")
        if score is None:
            out_lines.append(f"{i}. {t} (id:{mid})")
        else:
            out_lines.append(f"{i}. {t} (id:{mid}) — score: {score:.3f} [{method}]")
    return "\n".join(out_lines)


# ---------------------
# Diagnostics & plotting helpers
# ---------------------
def compute_rmse_from_reconstruction(svd_item_latent, movies_df: pd.DataFrame, ratings_df: pd.DataFrame, n_samples=2000):
    """
    Compute a best-effort RMSE by approximating predictions using item-latents.
    WARNING: this is approximate — we assume a global user proxy (mean item vector).
    Return None if not computable.
    """
    if ratings_df is None or len(ratings_df) == 0:
        return None

    try:
        sample = ratings_df.sample(n=min(n_samples, len(ratings_df)), random_state=42)
    except Exception:
        sample = ratings_df

    # baseline: predict global mean rating -> always computable
    baseline_rmse = None
    try:
        global_mean = float(sample["rating"].mean())
        baseline_rmse = sqrt(mean_squared_error(sample["rating"].astype(float), [global_mean]*len(sample)))
    except Exception:
        baseline_rmse = None

    # svd_approx: try map movieId -> index using movies_df
    svd_rmse = None
    if svd_item_latent is None or movies_df is None:
        return baseline_rmse, None

    # build mapping movieId -> index (best-effort)
    movieid_to_idx = {}
    try:
        # ensure movieId column exists and contains ints
        if "movieId" in movies_df.columns:
            for i, mid in enumerate(movies_df["movieId"].astype(str).tolist()):
                try:
                    movieid_to_idx[int(float(mid))] = i
                except Exception:
                    # try raw
                    try:
                        movieid_to_idx[int(mid)] = i
                    except Exception:
                        pass
    except Exception:
        movieid_to_idx = {}

    if len(movieid_to_idx) == 0:
        return baseline_rmse, None

    y_true = []
    y_pred = []
    mean_item_vec = None
    try:
        if svd_item_latent.ndim == 2:
            mean_item_vec = svd_item_latent.mean(axis=0)
    except Exception:
        mean_item_vec = None

    if mean_item_vec is None:
        return baseline_rmse, None

    for _, row in sample.iterrows():
        try:
            # accept either movieId column or movieId-like
            if "movieId" in row:
                mid = int(float(row["movieId"]))
            elif "movie_idx" in row:
                # if dataset stores indices
                mid = None
                try:
                    idx = int(row["movie_idx"])
                    if 0 <= idx < svd_item_latent.shape[0]:
                        item_vec = svd_item_latent[idx]
                        pred = float(item_vec.dot(mean_item_vec))
                        y_true.append(float(row.get("rating", 0.0)))
                        y_pred.append(pred)
                        continue
                except Exception:
                    continue
            else:
                continue
        except Exception:
            continue

        idx = movieid_to_idx.get(mid, None)
        if idx is None:
            continue
        if idx < 0 or idx >= svd_item_latent.shape[0]:
            continue

        item_vec = svd_item_latent[idx]
        try:
            pred = float(item_vec.dot(mean_item_vec))
        except Exception:
            continue

        y_true.append(float(row.get("rating", 0.0)))
        y_pred.append(pred)

    if len(y_true) == 0:
        return baseline_rmse, None

    try:
        svd_rmse = sqrt(mean_squared_error(y_true, y_pred))
    except Exception:
        svd_rmse = None

    return baseline_rmse, svd_rmse


def compute_svd_energy(svd_item_latent=None, explicit_svd=None, top_k=20):
    """
    Computes per-dimension energy (normalized).
    Returns dims (1..k) and energies array.
    """
    if explicit_svd is not None:
        if hasattr(explicit_svd, "explained_variance_ratio_"):
            evr = np.array(explicit_svd.explained_variance_ratio_)
            energies = evr[:top_k]
            dims = np.arange(1, len(energies)+1)
            return dims, energies
        if hasattr(explicit_svd, "singular_values_"):
            sv = np.array(explicit_svd.singular_values_)
            energies = (sv**2)[:top_k]
            dims = np.arange(1, len(energies)+1)
            if energies.max() > 0:
                energies = energies / energies.max()
            return dims, energies

    if svd_item_latent is not None:
        if isinstance(svd_item_latent, np.ndarray) and svd_item_latent.ndim == 2:
            col_norms = np.linalg.norm(svd_item_latent, axis=0)
            if col_norms.max() > 0:
                col_norms = col_norms / col_norms.max()
            dims = np.arange(1, min(len(col_norms), top_k) + 1)
            energies = col_norms[:len(dims)]
            return dims, energies

    return None, None


def fig_to_pil(fig, tight=True, dpi=100):
    buf = BytesIO()
    if tight:
        fig.tight_layout(pad=1.0)
    fig.savefig(buf, format="png", dpi=dpi)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    buf.close()
    plt.close(fig)
    return img


def make_rmse_plot(baseline_rmse, svd_rmse):
    # plot both baseline and svd values
    fig, ax = plt.subplots(figsize=(4,2.6))
    ax.set_title("Model RMSE")
    names = []
    vals = []
    if baseline_rmse is not None:
        names.append("Baseline")
        vals.append(baseline_rmse)
    if svd_rmse is not None:
        names.append("SVD (approx)")
        vals.append(svd_rmse)
    if len(vals) == 0:
        ax.text(0.5, 0.5, "No RMSE (missing data)", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return fig_to_pil(fig)
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylabel("RMSE")
    for i, v in enumerate(vals):
        ax.text(i, v + max(1e-6, max(vals)*0.03), f"{v:.3f}", ha="center")
    return fig_to_pil(fig)


def make_svd_energy_plot(dims, energies):
    if dims is None or energies is None:
        fig, ax = plt.subplots(figsize=(4.5,3))
        ax.text(0.5, 0.5, "No SVD energy (missing model)", ha="center", va="center")
        ax.set_xticks([])
        ax.set_yticks([])
        return fig_to_pil(fig)

    fig, ax = plt.subplots(figsize=(5,3))
    ax.plot(dims, energies, marker="o")
    ax.set_xlabel("Latent dimension")
    ax.set_ylabel("Normalized energy")
    ax.set_title("SVD item-latent energy (first dims)")
    ax.grid(True, alpha=0.3)
    return fig_to_pil(fig)


# ---------------------
# Main handler
# ---------------------
def recommend_handler(movies_input: str, n_recs: int, weights_str: str, include_graphs: bool):
    """
    movies_input: comma-separated titles
    weights_str: comma-separated two floats (svd_weight, content_weight)
    """
    # parse weights
    try:
        parts = [p.strip() for p in weights_str.split(",") if p.strip()]
        if len(parts) == 2:
            w = (float(parts[0]), float(parts[1]))
        else:
            w = (0.6, 0.4)
    except Exception:
        w = (0.6, 0.4)

    # run the existing recommend function (returns status + list)
    # If your recommender_utils.recommend_movies signature is different, adapt this call.
    try:
        status, recs = ru.recommend_movies(MODELS, movies_input, n_recs, weights=w)
    except Exception as e:
        # fallback: if function signature differs or errors, show error
        status = f"Recommendation error: {e}"
        recs = []

    pretty = format_pretty(recs)

    rmse_img = None
    svd_img = None
    status_str = f"{status} — Weights: {w}"

    if include_graphs:
        # try to load ratings CSV for RMSE (best-effort)
        ratings_df = None
        ratings_path = "movielens/ml-latest-small/ratings.csv"
        if os.path.exists(ratings_path):
            try:
                ratings_df = pd.read_csv(ratings_path)
            except Exception:
                ratings_df = None

        # try svd item latent / explicit svd
        svd_item_latent = MODELS.get("svd_item_latent")
        explicit_svd = MODELS.get("explicit_svd")
        movies_df = MODELS.get("movies_df")

        # compute baseline + svd approx rmse (best-effort)
        baseline_rmse, svd_rmse = compute_rmse_from_reconstruction(svd_item_latent, movies_df, ratings_df, n_samples=1500)
        rmse_img = make_rmse_plot(baseline_rmse, svd_rmse)

        dims, energies = compute_svd_energy(svd_item_latent=svd_item_latent, explicit_svd=explicit_svd, top_k=10)
        svd_img = make_svd_energy_plot(dims, energies)

    return pretty, status_str, rmse_img, svd_img


# ---------------------
# Gradio UI
# ---------------------
title = "Movie Recommendation (local demo)"
description = "Type movie titles you like (comma-separated). Choose number of recommendations and click Recommend."

with gr.Blocks(title=title) as demo:
    gr.Markdown(f"# {title}")
    gr.Markdown(description)

    with gr.Row():
        with gr.Column(scale=2):
            movies_input = gr.Textbox(label="Your liked movies (comma-separated)", placeholder="Interstellar, Fight Club, The Godfather")
            n_recs = gr.Slider(minimum=1, maximum=20, step=1, value=5, label="Number of recommendations")
            weights = gr.Textbox(value="0.6,0.4", label="Weights (svd,content)")
            include_graphs = gr.Checkbox(value=False, label="Include graphs (optional)")

            run_btn = gr.Button("Recommend")

        with gr.Column(scale=1):
            status_box = gr.Textbox(label="Status", interactive=False)
            recs_pretty = gr.Textbox(label="Recommendations (pretty)", interactive=False, lines=12)

            # Diagnostics column (works with Gradio 6.x)
            with gr.Column():
                gr.Markdown("#### Diagnostics")
                rmse_out = gr.Image(label="RMSE bar")
                svd_out = gr.Image(label="SVD energy")

    # wire up
    run_btn.click(fn=recommend_handler,
                  inputs=[movies_input, n_recs, weights, include_graphs],
                  outputs=[recs_pretty, status_box, rmse_out, svd_out])

# Launch
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)