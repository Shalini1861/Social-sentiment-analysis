
# app.py
from flask import Flask, render_template, request
import pickle
import os

# Load saved model and vectorizer (gracefully handle missing files)
model = None
vectorizer = None
MODEL_PATH = 'sentiment_model.pkl'
VECTORIZER_PATH = 'tfidf_vectorizer.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    try:
        model = pickle.load(open(MODEL_PATH, 'rb'))
        vectorizer = pickle.load(open(VECTORIZER_PATH, 'rb'))
    except Exception as e:
        # If loading fails, keep model as None and print the error for debugging
        print(f"Failed to load model/vectorizer: {e}")
else:
    print(f"Model files not found. Expected: {MODEL_PATH}, {VECTORIZER_PATH}")

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['text']
    if model is None or vectorizer is None:
        # Inform the user to train/generate the model files
        return render_template('index.html', prediction_text=('Model not available. '
                                                             'Run `sentiment_model.py` to train and '
                                                             'create `sentiment_model.pkl` and `tfidf_vectorizer.pkl`.'))
    vectorized_text = vectorizer.transform([text])
    prediction = model.predict(vectorized_text)[0]

    sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"
    return render_template('index.html', prediction_text=f'Sentiment: {sentiment}')

if __name__ == "__main__":
    app.run(debug=True)
