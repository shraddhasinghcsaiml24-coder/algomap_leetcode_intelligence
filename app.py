from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="LeetCode Intelligence", page_icon="🧠", layout="wide")

# Load saved models
folder = Path(__file__).parent / "model"

model = joblib.load(folder / "classifier.pkl")
tfidf = joblib.load(folder / "tfidf.pkl")
mlb = joblib.load(folder / "mlb.pkl")
vectorizer = joblib.load(folder / "similarity_vectorizer.pkl")
question_vectors = joblib.load(folder / "question_vectors.pkl")
df = pd.read_pickle(folder / "questions.pkl")

st.title("🧠 LeetCode Intelligence")
st.write("AI-powered DSA Question Analyzer")

question = st.text_area("Enter your LeetCode question")

if st.button("Analyze Question"):
    if question.strip():
        # Topic prediction
        vector = tfidf.transform([question])
        topics = mlb.inverse_transform(model.predict(vector))

        st.subheader("Predicted Topics")
        if topics and topics[0]:
            st.write(", ".join(topics[0]))
        else:
            st.write("No topic predicted.")

        # Similar questions
        scores = cosine_similarity(
            vectorizer.transform([question]), question_vectors
        ).flatten()

        st.subheader("Similar Questions")
        for idx in scores.argsort()[::-1][:5]:
            st.write(df.iloc[idx]["title"], "| Similarity:", round(scores[idx] * 100, 2), "%")
    else:
        st.warning("Please enter a question!")