import os
import pickle
import numpy as np
import pandas as pd
from typing import List, Union

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

# Auto-provision system resource dependencies including updated punkt_tab requirements
for resource in ['punkt', 'punkt_tab', 'stopwords']:
    try:
        if resource == 'punkt_tab':
            nltk.data.find('tokenizers/punkt_tab')
        elif resource == 'punkt':
            nltk.data.find('tokenizers/punkt')
        else:
            nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download(resource, quiet=True)

class OnlineSentimentPipeline:
    def __init__(self, language: str = 'english'):
        """
        Advanced Continuous Learning NLP Engine. Uses HashingVectorizer to maintain 
        a constant feature dimension across streaming iterations.
        """
        self.stop_words = set(stopwords.words(language)) - {'not', "don't", 'no', 'never', 'against'}
        self.stemmer = SnowballStemmer(language)
        
        self.vectorizer = HashingVectorizer(
            ngram_range=(1, 2),
            n_features=2**14, 
            alternate_sign=False
        )
        
        self.model = SGDClassifier(loss='log_loss', penalty='l2', alpha=1e-4, random_state=42)
        self.classes = np.array(['negative', 'neutral', 'positive'])

    def clean_text(self, text: str) -> str:
        """Applies normalization, tokenization, stopword filtering, and stemming."""
        if not isinstance(text, str):
            return ""
        text = text.lower().strip()
        tokens = word_tokenize(text)
        cleaned = [
            self.stemmer.stem(t) for t in tokens 
            if t.isalnum() and t not in self.stop_words
        ]
        return " ".join(cleaned)

    def preprocess_series(self, series: pd.Series) -> List[str]:
        return series.apply(self.clean_text).tolist()

    def partial_fit_online(self, raw_text: str, true_label: str):
        """Updates model weights dynamically on a single incoming streaming feedback vector."""
        cleaned = self.clean_text(raw_text)
        X_hashed = self.vectorizer.transform([cleaned])
        y_hashed = np.array([true_label])
        self.model.partial_fit(X_hashed, y_hashed, classes=self.classes)

    def predict(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        cleaned_texts = [self.clean_text(t) for t in texts]
        X_features = self.vectorizer.transform(cleaned_texts)
        return self.model.predict(X_features)

    def save_checkpoint(self, model_path: str = 'model.pkl'):
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

    def load_checkpoint(self, model_path: str = 'model.pkl'):
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            print("Model checkpoint loaded successfully.")