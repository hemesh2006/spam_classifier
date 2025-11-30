import re
import pandas as pd
import streamlit as st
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
        
        if isinstance(X, list):
            X = pd.Series(X)
        return X.apply(self.clean_text)

pipe = joblib.load("spam_pipeline.pkl")

st.set_page_config(page_title="Spam Classifier", layout="centered")
st.title("📩 Spam/Ham Classifier")

st.write("Enter a message below to check if it's Spam or Ham:")

user_input = st.text_area("Type your message here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        
        text_series = pd.Series([user_input])
        prediction = pipe.predict(text_series)[0]
        prediction_proba = pipe.predict_proba(text_series)[0][prediction]

        
        if prediction == 1:
            st.markdown(f"<h2 style='color:red'>Spam 🚫 ({prediction_proba*100:.2f}% confidence)</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 style='color:green'>Ham ✅ ({prediction_proba*100:.2f}% confidence)</h2>", unsafe_allow_html=True)
