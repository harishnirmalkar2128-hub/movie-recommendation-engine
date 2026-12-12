# 🎬 Movie Recommendation Engine using Embedding Neural Networks

An embedding-based neural recommender system built on the **MovieLens** dataset, 
with an interactive **Streamlit** web app. Users pick 5 favorite movies and instantly 
receive personalized Top-10 recommendations powered by learned user and item embeddings.

---

## 📊 Results

| Model | RMSE ↓ | HR@10 ↑ | NDCG@10 ↑ |
|---|---|---|---|
| Popularity Baseline | — | — | — |
| Average Rating Baseline | — | — | — |
| **Embedding NN (ours)** | **0.xx** | **0.xx** | **0.xx** |

> Our embedding model beats the popularity baseline by **xx%** on HR@10.

---

## ✨ Features

- 🧠 User & movie embeddings learned via a neural network with an MLP head
- ⭐ Rating prediction (MSE) **and** implicit feedback (BCE with negative sampling)
- 🎭 Side information: movie genres + user age bucket
- 🔥 Top-10 unseen movie recommendations for any user
- 📈 Embedding visualization with t-SNE (similar genres cluster together)
- 🌐 Interactive Streamlit web app

---

## 🛠️ Tech Stack

- **Model:** PyTorch (Embedding layers + MLP)
- **Data:** MovieLens 100K / 1M
- **Frontend:** Streamlit
- **Viz:** Matplotlib / Plotly / scikit-learn (t-SNE)

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone [https://github.com/harishnirmalkar2128-hub/movie-recommendation-engine.git](https://github.com/harishnirmalkar2128-hub/movie-recommendation-engine.git)
cd movie-recommendation-engine
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the MovieLens dataset
Download the dataset from the [GroupLens MovieLens page](https://grouplens.org/datasets/movielens/) and place the extracted files inside the **`data/`** folder.

### 4. Run the app
```bash
streamlit run app.py
```
---
📁 Project Structure

```table
├── app.py               # Streamlit web app (UI)
├── model.py             # Embedding NN architecture
├── train.py             # Training loop
├── recommend.py         # Top-N recommendation logic
├── data/                # MovieLens dataset (gitignored)
├── requirements.txt
└── README.md
```
---
---

## 📸 Screenshots & Results

### 🖥️ Web App Interface
Here is a glimpse of the interactive Streamlit application where users can select their favorite movies and get personalized recommendations.

![App Interface](screenshots/main.png)

### 📈 Embedding Visualization (t-SNE)
A t-SNE projection of the learned movie embeddings. The visualization confirms that similar movies cluster together in the latent space.

![t-SNE Visualization](screenshots/results.png)


---
🧪 Experiments
* **Embedding sizes tested: 8, 16, 32, 64**
* **Regularization: dropout + weight decay + early stopping**
* **Loss functions compared: MSE (rating prediction) vs BCE (implicit feedback)**

  ---
📝 Report
* **Cold-start problem**: For new users, the system falls back to
popularity-based recommendations until enough interactions are collected.

* **Popularity bias**: The popularity baseline over-recommends blockbuster
movies; the embedding model surfaces more diverse, personalized picks.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!  
Feel free to check the [issues page](https://github.com/harishnirmalkar2128-hub/form-digitizer/issues) if you want to report a bug or suggest a new feature.

---

## 📝 License

This project is created for academic purposes (**MCA Final Year Project**). It is open-source and free to use for learning and research.

---

## 👨‍💻 Author

* **Name:** Harish Nirmalkar
* **Course:** Master of Computer Applications (MCA)
* **GitHub:** [@harishnirmalkar2128-hub](https://github.com/harishnirmalkar2128-hub)
* **LinkedIn:** [Harish Nirmalkar](https://www.linkedin.com/in/harish-nirmalkar2128/)


