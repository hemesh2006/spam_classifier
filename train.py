# save_model.py
import re
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB



class TextPreprocessor(BaseEstimator, TransformerMixin):

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.apply(self.clean_text)



df = pd.read_csv(r"C:\Users\HP\Downloads\spam.csv", encoding='latin-1')[["v1", "v2"]]
df.columns = ["label", "text"]
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


pipeline = Pipeline([
    ("prep", TextPreprocessor()),
    ("tfidf", TfidfVectorizer()),
    ("clf", MultinomialNB())
])

pipeline.fit(X_train, y_train)

joblib.dump(pipeline, "spam_pipeline.pkl")

print("Pipeline saved successfully!")
