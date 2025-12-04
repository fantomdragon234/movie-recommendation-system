🎬 Movie Recommendation System

A machine-learning–based movie recommendation system built using TF-IDF cosine similarity, SVD latent factors, and an interactive Gradio UI.
This project uses the MovieLens dataset and combines content-based + latent-factor signals for hybrid recommendations.

⸻

🚀 Features
	•	🔍 Content-Based Recommendations (TF-IDF similarity of movie descriptions)
	•	🧠 Latent Factor Model (SVD) for semantic taste detection
	•	🧪 Hybrid Scoring combining content + SVD
	•	📊 Evaluation Metrics
	•	RMSE approximation
	•	SVD latent-energy plot
	•	🖥 Gradio Web Interface
	•	📦 Reproducible Training Pipeline (train_and_save_models.py)

  📁 Project Structure
  movie-recommendation-system/
│
├── gradio_app.py              # Main Web UI
├── recommender_utils.py       # Recommendation logic
├── train_and_save_models.py   # Training pipeline
├── compute_and_save_svd.py    # SVD computation helper
│
├── models/                    # Saved TF-IDF, SVD, metadata
├── movielens/                 # Dataset (ratings, movies)
├── assets/                    # Diagrams, screenshots
│
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
└── LICENSE                    # MIT License

📦 Installation & Setup

1️⃣ Clone Repository
git clone https://github.com/fantomdragon234/movie-recommendation-system.git
cd movie-recommendation-system
2️⃣ Create a Virtual Environment
python -m venv venv
source venv/bin/activate    # Mac / Linux
venv\Scripts\activate       # Windows
3️⃣ Install Dependencies
pip install -r requirements.txt
4️⃣ Train Models (runs once)
python train_and_save_models.py
5️⃣ Launch Gradio App
python gradio_app.py


⸻

🧠 How the Recommendation Works

1. TF-IDF Content Similarity
	•	Movie descriptions → TF-IDF vectors
	•	Recommend based on cosine similarity

2. SVD Latent Factors
	•	Decompose user–movie rating matrix
	•	Capture hidden taste dimensions
	•	Use vector similarity for scoring

3. Hybrid Model

Score =0.6 × SVD_score  +  0.4 × TF-IDF_score

<img width="1196" height="728" alt="Screenshot 2025-12-05 at 2 34 50 AM" src="https://github.com/user-attachments/assets/f81cabe5-cfe7-426a-8316-63053e989b07" />

📊 Evaluation

The app computes (optional):

✔️ RMSE Approximation

Evaluates reconstruction quality of latent-factor predictions.

✔️ SVD Latent Energy Plot

Shows how much information is stored in each dimension.

🧪 Example Liked Movies Input
Interstellar, The Prestige, The Dark Knight, Inception


📝 License

This project is licensed under the MIT License.

⸻

🙋 Author

Abhimanyu Chauhan
Machine Learning Enthusiast & Developer
GitHub: https://github.com/fantomdragon234


