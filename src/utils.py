import joblib
import os

def save_model(model, file_path):
    """Save a model or vectorizer to a file, creating directories if needed."""
    # Ensure the directory exists
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)

def load_model(file_path):
    """Load a model or vectorizer from a file."""
    return joblib.load(file_path)
