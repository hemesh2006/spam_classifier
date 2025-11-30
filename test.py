
import re
import joblib
from sklearn.base import BaseEstimator, TransformerMixin



class TextPreprocessor(BaseEstimator, TransformerMixin):

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        
        return [self.clean_text(t) for t in X]


pipe = joblib.load("spam_pipeline.pkl")

text = input("Enter message: ")

pred = pipe.predict([text])[0]
label = "spam" if pred == 1 else "ham"

print("Prediction:", label)
