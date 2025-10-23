from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Global models
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))

def get_embeddings(texts):
    return embedder.encode(texts, batch_size=64, show_progress_bar=True)

def fit_tfidf(texts):
    X = tfidf.fit_transform(texts)
    joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")
    return X

def load_tfidf():
    return joblib.load("models/tfidf_vectorizer.joblib")
