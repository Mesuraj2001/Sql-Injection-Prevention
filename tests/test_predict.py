# tests/test_predict.py
import unittest
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.predict import predict_sql_injection
from src.utils import save_model


class TestPredict(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up test data and model before any tests run."""
        cls.test_query = 'SELECT * FROM users WHERE id=1'

        # Create and save sample model and vectorizer
        cls.vectorizer = TfidfVectorizer()
        cls.vectorizer.fit(['SELECT * FROM users', 'DROP TABLE students', 'SELECT name FROM employees'])

        cls.model = LogisticRegression()
        cls.model.fit(cls.vectorizer.transform(['SELECT * FROM users', 'DROP TABLE students']), [0, 1])

        save_model(cls.model, 'models/sql_injection_model.pkl')
        save_model(cls.vectorizer, 'models/vectorizer.pkl')

    def test_predict_sql_injection(self):
        """Test the SQL injection prediction functionality."""
        prediction = predict_sql_injection(self.test_query)
        self.assertIn(prediction, [0, 1])  # Assuming 0: Normal, 1: SQL Injection

    @classmethod
    def tearDownClass(cls):
        """Clean up test files after tests run."""
        import os
        if os.path.exists('models/sql_injection_model.pkl'):
            os
