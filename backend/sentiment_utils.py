from textblob import TextBlob
from transformers import pipeline

def get_polarity(text):
    return TextBlob(text).sentiment.polarity

# optional: better transformer sentiment
sentiment_pipe = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment", top_k=None)

def get_sentiment_transformer(text):
    res = sentiment_pipe(text)[0]
    return {res['label']: res['score'] for res in res}
