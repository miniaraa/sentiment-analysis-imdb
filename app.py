import streamlit as st
import joblib

from utils import clean_text

model = joblib.load("sentiment_model.joblib")

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="🎬"
)

st.title("🎬 Sentiment Analysis")

st.write(
    "Enter a movie review and the model will predict whether it is Positive or Negative."
)

text = st.text_area(
    "Movie Review",
    height=200
)

if st.button("Analyze"):

    if text.strip():

        proba = model.predict_proba([text])[0]

        if proba[1] > proba[0]:
            st.success("Positive Review")
        else:
            st.error("Negative Review")

        st.write(
            f"Positive probability: {proba[1]*100:.2f}%"
        )

        st.write(
            f"Negative probability: {proba[0]*100:.2f}%"
        )

    else:
        st.warning("Please enter a review.")
