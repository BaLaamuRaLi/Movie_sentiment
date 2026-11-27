
# IMDb Movie Review Sentiment Analysis Application

# 1. Objective

This project is an end-to-end Machine Learning web application that classifies movie reviews as **Positive** or **Negative** with calibrated confidence probabilities. Built on the **IMDb Large Movie Review Dataset (50,000 reviews)**, the system combines a unified **Scikit-Learn NLP Pipeline** with **MLflow** experiment tracking, **Pytest** behavioral validation, an interactive **Streamlit + Plotly** dashboard, **SQLite** persistence, live proportion monitoring, and **Docker** containerization.

---

# 2. System Architecture

![architecture](assets/architecture.svg)



## Project Folder Structure

![folder structure](assets/folder_structure.svg)


---

# 3. Machine Learning & NLP Pipeline (`src/preprocessing.py` & `train.py`)

### Why Logistic Regression + TF-IDF?

- **High-Dimensional Sparse Text:** TF-IDF transforms text into a 50,000-feature sparse matrix of unigrams and bigrams (`ngram_range=(1, 2)`). Linear models like Logistic Regression excel on high-dimensional text data, training in seconds while matching linear SVM accuracy (~89–90%).
- **Native Calibrated Probabilities:** Unlike standard SVMs (which output geometric margins and require slow Platt scaling for probabilities), Logistic Regression natively outputs well-calibrated probabilities via the **Sigmoid function**.
- **Feature Interpretability:** Learned model weights (`coef_`) map directly to individual words and bigrams, enabling real-time word-level explainability in the UI.

### Text Preprocessing & Negation Handling

1. **HTML & Noise Removal:** Strips tags, punctuation, and extra whitespace while lowercasing text.
2. **Negation-Aware Tagging:** Expands negative contractions (`n't` \(\rightarrow \) `not`) and attaches a `_neg` suffix to words immediately following negation cues (`not`, `no`, `never`) so the model distinguishes _"boring"_ (negative) from _"not boring_neg"_ (positive).
3. **Unified `Pipeline` Object:** Chaining `TextCleaner`, `TfidfVectorizer`, and `LogisticRegression` into one `sklearn.pipeline.Pipeline` guarantees **zero training-serving skew**—the exact same preprocessing runs automatically during training, testing, and live Streamlit inference.

---

# 4. MLOps, Testing & Containerization

|MLOps Pillar|Implementation|Purpose|
|---|---|---|
|**Experiment Tracking & Versioning**|**MLflow** (`mlflow.sklearn`)|Logs hyperparameters (`max_features`, `C`, `ngram_range`), evaluation metrics (`Accuracy`, `F1-Score`, `ROC-AUC`), and versions the serialized pipeline artifact.|
|**Automated Behavioral Testing**|**Pytest** (`tests/test_model.py`)|Validates structural integrity on **empty/whitespace inputs**, **1–2 word short reviews**, and **negation-containing phrases**.|
|**Data Persistence & Monitoring**|**SQLite** (`reviews.db`) + Python `logging`|Stores every review, timestamp, and probability permanently, while tracking cumulative **Positive vs. Negative prediction proportions** to detect prediction drift.|
|**Containerization**|**Docker** (`Dockerfile`)|Packages Python 3.12, exact pinned libraries, `src/`, `models/`, and `app.py` into an isolated Linux image exposed on port `8501`.|

---

5. Interactive Dashboard & Visualizations (`app.py`)

6. **Prediction Banner:** Displays clear `GOOD / POSITIVE` or `BAD / NEGATIVE` classification alongside the exact confidence score.
7. **Probability Split Bar Chart:** Contrasts Positive vs. Negative probability percentages for the active review.
8. **Word Importance Chart (Local Explainability):** Multiplies the active review's non-zero TF-IDF vector values by the classifier's learned weights (`tfidf_vec * clf.coef_`) to plot the top positive (green) and negative (red) word drivers.
9. **Historical Sentiment Donut Chart & Data Table:** Queries `reviews.db` to display overall logged sentiment proportions, a searchable history table, and a one-click **Clear Stored Reviews** reset control.

---



