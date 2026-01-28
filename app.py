from flask import Flask, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Initialize app
app = Flask(__name__)

# Load trained ML model & vectorizer
model = pickle.load(open("ml_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# NLP setup
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

# API endpoint
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["text"]

    clean = clean_text(text)
    vector = tfidf.transform([clean])
    prediction = model.predict(vector)[0]

    return jsonify({
        "input_text": text,
        "prediction": "REAL" if prediction == 1 else "FAKE"
    })

if __name__ == "__main__":
    app.run(debug=True)