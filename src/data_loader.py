# src/data_loader.py
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


def load_data(file_path):
    """Load data from a CSV file."""
    return pd.read_csv(file_path)


def preprocess_data(df):
    """Preprocess the data: Vectorize text and split into training and testing sets."""
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['query'])
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test, vectorizer
