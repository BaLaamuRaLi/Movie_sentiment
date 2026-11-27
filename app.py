import logging
import os
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Page Config & Production Logging Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IMDb Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
)

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/predictions.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

DB_PATH = "reviews.db"
MODEL_PATH = "models/sentiment_pipeline.pkl"


# ---------------------------------------------------------------------------
# 2. Load Cached Pipeline & Initialize SQLite Storage
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at `{MODEL_PATH}`. Please run `python train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                review TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                positive_prob REAL NOT NULL,
                negative_prob REAL NOT NULL
            )
            """
        )


def save_prediction(review: str, sentiment: str, pos_prob: float, neg_prob: float):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions (timestamp, review, sentiment, positive_prob, negative_prob)
            VALUES (?, ?, ?, ?, ?)
            """,
            (timestamp, review, sentiment, pos_prob, neg_prob),
        )


def load_history() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT timestamp, review, sentiment, positive_prob, negative_prob FROM predictions ORDER BY id DESC",
            conn,
        )

def clear_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM predictions")
        # Reset the auto-increment ID counter back to 1
        conn.execute("DELETE FROM sqlite_sequence WHERE name='predictions'")

# ---------------------------------------------------------------------------
# 3. Word Importance Helper (TF-IDF * Logistic Regression Coefs)
# ---------------------------------------------------------------------------
def get_word_contributions(pipeline, review_text: str, top_n: int = 10) -> pd.DataFrame:
    cleaner = pipeline.named_steps["cleaner"]
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    cleaned = cleaner.transform([review_text])
    tfidf_vec = tfidf.transform(cleaned)
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]

    # Multiply TF-IDF weight of words present in this review by their learned model coefficient
    nonzero_indices = tfidf_vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return pd.DataFrame(columns=["feature", "impact", "direction"])

    contributions = []
    for idx in nonzero_indices:
        impact = float(tfidf_vec[0, idx] * coefs[idx])
        contributions.append(
            {
                "feature": feature_names[idx],
                "impact": round(impact, 4),
                "direction": "Positive Driver" if impact >= 0 else "Negative Driver",
            }
        )

    df_contrib = pd.DataFrame(contributions)
    # Sort by absolute impact and take top N most influential terms
    df_contrib["abs_impact"] = df_contrib["impact"].abs()
    df_contrib = df_contrib.sort_values("abs_impact", ascending=False).head(top_n)
    return df_contrib.sort_values("impact", ascending=True)


# ---------------------------------------------------------------------------
# 4. Initialize App State
# ---------------------------------------------------------------------------
init_db()
pipeline = load_pipeline()
history_df = load_history()

# ---------------------------------------------------------------------------
# 5. Sidebar: Live Monitoring & Prediction Proportions
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Production Monitoring")
    total_preds = len(history_df)
    if total_preds > 0:
        pos_count = int((history_df["sentiment"] == "Positive").sum())
        neg_count = int((history_df["sentiment"] == "Negative").sum())
        pos_ratio = (pos_count / total_preds) * 100
        neg_ratio = (neg_count / total_preds) * 100

        st.metric("Total Logged Reviews", total_preds)
        col_s1, col_s2 = st.columns(2)
        col_s1.metric("Positive %", f"{pos_ratio:.1f}%")
        col_s2.metric("Negative %", f"{neg_ratio:.1f}%")

        # --- NEW: Clear Stored Data Button ---
        if st.button("Clear Stored Reviews", use_container_width=True):
            clear_history()
            logging.info("Database cleared by user: all stored predictions deleted.")
            st.rerun()
    else:
        st.info("No reviews logged yet. Submit a review to start tracking proportions.")

    st.divider()
    st.caption("Model: TF-IDF + Logistic Regression Pipeline")
    st.caption("Storage: SQLite (`reviews.db`) + `logs/predictions.log`")

# ---------------------------------------------------------------------------
# 6. Main Interface: Input & Prediction
# ---------------------------------------------------------------------------
st.title("IMDb Movie Review Sentiment Analyzer")
st.write("Enter a movie review below to predict its sentiment, inspect word-level drivers, and log results.")

review_input = st.text_area(
    "Movie Review",
    height=150,
    placeholder="Example: An absolute masterpiece! The cinematography was breathtaking and the acting felt deeply authentic.",
)

if st.button("Predict Sentiment", type="primary"):
    if not review_input or not review_input.strip():
        st.warning("⚠️ Please enter a non-empty movie review before clicking Predict.")
    else:
        # Run unified pipeline (Cleaner -> TF-IDF -> Logistic Regression)
        pred_label = int(pipeline.predict([review_input])[0])
        probas = pipeline.predict_proba([review_input])[0]
        neg_prob = round(float(probas[0]) * 100, 2)
        pos_prob = round(float(probas[1]) * 100, 2)
        sentiment = "Positive" if pred_label == 1 else "Negative"

        # Save to SQLite database
        save_prediction(review_input.strip(), sentiment, pos_prob, neg_prob)

        # Refresh history and log live prediction proportions
        history_df = load_history()
        total = len(history_df)
        pos_prop = (history_df["sentiment"] == "Positive").mean() * 100
        neg_prop = (history_df["sentiment"] == "Negative").mean() * 100
        logging.info(
            f"Prediction={sentiment} (Pos={pos_prob}%, Neg={neg_prob}%) | "
            f"Cumulative Proportions: Pos={pos_prop:.1f}%, Neg={neg_prop:.1f}% (Total={total})"
        )

        # Display Raw Prediction Banner
        st.subheader("Prediction Result")
        if sentiment == "Positive":
            st.success(f"**GOOD / POSITIVE REVIEW** — Confidence: **{pos_prob}%**")
        else:
            st.error(f"**BAD / NEGATIVE REVIEW** — Confidence: **{neg_prob}%**")

        # -------------------------------------------------------------------
        # 7. Current Review Visualizations (2 Columns)
        # -------------------------------------------------------------------
        st.subheader("Review Sentiment Breakdown")
        viz_col1, viz_col2 = st.columns(2)

        with viz_col1:
            prob_df = pd.DataFrame(
                {
                    "Sentiment": ["Negative", "Positive"],
                    "Probability (%)": [neg_prob, pos_prob],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Sentiment",
                y="Probability (%)",
                color="Sentiment",
                color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c"},
                range_y=[0, 100],
                text="Probability (%)",
                title="Positive vs. Negative Probability",
            )
            fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_prob.update_layout(showlegend=False)
            st.plotly_chart(fig_prob, use_container_width=True)

        with viz_col2:
            contrib_df = get_word_contributions(pipeline, review_input)
            if not contrib_df.empty:
                fig_words = px.bar(
                    contrib_df,
                    x="impact",
                    y="feature",
                    orientation="h",
                    color="direction",
                    color_discrete_map={
                        "Positive Driver": "#2ecc71",
                        "Negative Driver": "#e74c3c",
                    },
                    title="Top Words Driving This Prediction",
                    labels={"impact": "Sentiment Contribution Score", "feature": "Word / Bigram"},
                )
                st.plotly_chart(fig_words, use_container_width=True)
            else:
                st.info("None of the words in this short input matched the model's vocabulary.")

# ---------------------------------------------------------------------------
# 8. Historical Reviews & Overall Proportions Section
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Stored Reviews")

if history_df.empty:
    st.info("No predictions stored yet. Enter a review above to populate the database!")
else:
    hist_col1, hist_col2 = st.columns([1, 2])

    with hist_col1:
        counts = history_df["sentiment"].value_counts().reset_index()
        counts.columns = ["Sentiment", "Count"]
        fig_pie = px.pie(
            counts,
            names="Sentiment",
            values="Count",
            color="Sentiment",
            color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c"},  
            title="Overall Logged Sentiment Share",  
            hole=0.4,  
            )  
    st.plotly_chart(fig_pie, use_container_width=True)

    with hist_col2:  
        st.write("**Recent Stored Predictions (SQLite Database)**")  
        st.dataframe(history_df, use_container_width=True, height=320)