# src/model.py
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from src.data_loader import load_data, preprocess_data


def train_model():
    """Train a logistic regression model and save it."""
    df = load_data('data/sql_injections.csv')
    X_train, X_test, y_train, y_test, vectorizer = preprocess_data(df)

    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Save the model and vectorizer
    joblib.dump(model, 'models/sql_injection_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')

    # Evaluate the model
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred)

    with open('models/model_evaluation_report.txt', 'w') as f:
        f.write(report)
