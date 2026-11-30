
import joblib
import gradio as gr

from utils import clean_text

model = joblib.load("sentiment_model.joblib")

def predict(text):

    if not text.strip():
        raise gr.Error("Please enter a review")

    proba = model.predict_proba([text])[0]

    return {
        "Negative": float(proba[0]),
        "Positive": float(proba[1])
    }

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=5,
        label="Movie Review"
    ),
    outputs=gr.Label(
        num_top_classes=2
    ),
    title="Sentiment Analysis",
    description="IMDB Movie Review Sentiment Classifier"
)

if __name__ == "__main__":
    demo.launch()
