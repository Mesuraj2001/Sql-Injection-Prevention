# src/predict.py
import joblib
from src.utils import load_model

def predict_sql_injection(query):
    """Predict if the given query is an SQL injection."""
    model = load_model('models/sql_injection_model.pkl')
    vectorizer = load_model('models/vectorizer.pkl')
    query_vectorized = vectorizer.transform([query])
    prediction = model.predict(query_vectorized)
    return int(prediction[0])
