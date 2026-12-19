
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")

model = None
vectorizer = None

def load_model():
    global model, vectorizer
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

def predict_message(message):
    if model is None or vectorizer is None:
        load_model()

    transformed_message = vectorizer.transform([message])
    prediction = model.predict(transformed_message)[0]
    probabilities = model.predict_proba(transformed_message)[0]

    return {
        "prediction": "Spam" if prediction == 1 else "Ham",
        "probability": float(max(probabilities)),
        "spam_probability": float(probabilities[1]),
        "ham_probability": float(probabilities[0])
    }
