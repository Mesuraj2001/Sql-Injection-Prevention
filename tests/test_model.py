# tests/test_model.py
import unittest
import pandas as pd
from src.data_loader import preprocess_data
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from src.utils import save_model, load_model


class TestModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load sample data
        data = {
            'query': ['SELECT * FROM users', 'DROP TABLE students', 'SELECT id FROM orders WHERE id = 1'],
            'label': [0, 1, 0]
        }
        df = pd.DataFrame(data)

        # Preprocess data
        cls.X_train, cls.X_test, cls.y_train, cls.y_test, cls.vectorizer = preprocess_data(df)

        # Train model
        cls.model = LogisticRegression()
        cls.model.fit(cls.X_train, cls.y_train)

        # Save the model and vectorizer
        save_model(cls.model, 'models/sql_injection_model.pkl')
        save_model(cls.vectorizer, 'models/vectorizer.pkl')

    def test_model_training(self):
        # Predict on the test set
        y_pred = self.model.predict(self.X_test)

        # Test classification report
        report = classification_report(self.y_test, y_pred)
        self.assertIn('precision', report)
