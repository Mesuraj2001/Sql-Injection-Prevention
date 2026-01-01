# tests/test_data_loader.py
import unittest
import pandas as pd
from src.data_loader import preprocess_data


class TestPreprocessData(unittest.TestCase):

    def setUp(self):
        # Create a sample DataFrame
        data = {
            'query': ['SELECT * FROM users', 'DROP TABLE students', 'SELECT id FROM orders WHERE id = 1'],
            'label': [0, 1, 0]
        }
        self.df = pd.DataFrame(data)

    def test_preprocess_data(self):
        X_train, X_test, y_train, y_test, vectorizer = preprocess_data(self.df)

        self.assertEqual(X_train.shape[0] + X_test.shape[0], self.df.shape[0])
        self.assertEqual(len(y_train) + len(y_test), len(self.df))
        self.assertTrue(vectorizer)
