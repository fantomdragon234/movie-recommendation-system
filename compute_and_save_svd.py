# compute_and_save_svd.py
# Quick script: compute TruncatedSVD on existing tfidf_matrix and save artifacts
import os
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD

MODELS_DIR = "models"
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_matrix.joblib")    # adjust name if different
# Many projects save with these names: 'tfidf_matrix.joblib', 'tfidf_vectorizer.joblib'
# If your files have different names, edit paths accordingly.

# best-effort auto-discover tfidf matrix if file names different
if not os.path.exists(TFIDF_PATH):
    # try joblib file that your repo probably has (inspect models/)
    for fname in os.listdir(MODELS_DIR):
        if "tfidf" in fname and fname.endswith(".joblib"):
            TFIDF_PATH = os.path.join(MODELS_DIR, fname)
            break

print("Using TFIDF file:", TFIDF_PATH)
tfidf = joblib.load(TFIDF_PATH)   # probably a scipy sparse matrix

# choose components (match train script; 64 is used in training example)
n_components = 64
print(f"Computing TruncatedSVD (n_components={n_components}). This may take a minute...")
svd = TruncatedSVD(n_components=n_components, random_state=42)
item_latent = svd.fit_transform(tfidf)   # shape = (n_items, n_components)

print("SVD done. Shapes:", getattr(tfidf, "shape", None), item_latent.shape)

# Save artifacts
svd_path = os.path.join(MODELS_DIR, "explicit_svd.joblib")
item_latent_path = os.path.join(MODELS_DIR, "svd_item_latent.joblib")
joblib.dump(svd, svd_path, compress=3)
joblib.dump(item_latent, item_latent_path, compress=3)

print("Saved explicit_svd ->", svd_path)
print("Saved svd_item_latent ->", item_latent_path)