import os
import json # Added to load metrics
from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from preprocess import preprocess
from youtube_comments_fetcher import get_video_comments
from sentiment_utils import get_polarity

app = Flask(__name__)
CORS(app)

# --- Configuration ---
MODEL_PATH = "models/youtube_multilabel_transformer"
METRICS_FILE_PATH = os.path.join(MODEL_PATH, "evaluation_metrics.json") # Path to metrics file
LABELS = ["spam", "toxic", "positive"]

# --- Load Model ---
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device set to use {device}")
except Exception as e:
    print(f"Error loading model from {MODEL_PATH}: {e}")
    tokenizer, model, device = None, None, "cpu"

# --- Load Evaluation Metrics ---
evaluation_metrics = {} # Default empty dict
try:
    with open(METRICS_FILE_PATH, 'r') as f:
        evaluation_metrics = json.load(f)
    if not isinstance(evaluation_metrics, dict):
        print(f"Warning: {METRICS_FILE_PATH} did not contain a valid JSON object. Metrics will be empty.")
        evaluation_metrics = {}
    else:
        print(f"Successfully loaded {METRICS_FILE_PATH}")
except FileNotFoundError:
    print(f"Warning: {METRICS_FILE_PATH} not found. Performance metrics will be empty.")
    evaluation_metrics = {}
except json.JSONDecodeError:
    print(f"Warning: Could not decode JSON from {METRICS_FILE_PATH}. Performance metrics will be empty.")
    evaluation_metrics = {}
except Exception as e:
    print(f"Error loading evaluation metrics: {e}. Performance metrics will be empty.")
    evaluation_metrics = {}


# --- ADJUST YOUR THRESHOLDS HERE ---
TOXIC_THRESHOLD = 0.08
SPAM_THRESHOLD = 0.08
POSITIVE_THRESHOLD = 0.09
# --- END OF THRESHOLDS ---


@app.route("/analyze", methods=["POST"])
def analyze():
    global evaluation_metrics

    if not tokenizer or not model:
        return jsonify({"error": "AI model not loaded. Please train the model first."}), 500

    data = request.json
    video_id = data.get("videoId")
    if not video_id:
        return jsonify({"error": "videoId missing"}), 400

    try:
        df = get_video_comments(video_id)
    except Exception as e:
         print(f"Error fetching comments for {video_id}: {e}")
         return jsonify({"error": f"Failed to fetch comments: {e}"}), 500

    # Handle empty dataframe *after* trying to fetch comments
    if df.empty:
        print(f"No comments found for video ID: {video_id}")
        return jsonify({
            "summary": { "total_comments": 0, "spam_percent": 0.0, "toxic_percent": 0.0, "positive_percent": 0.0, "avg_sentiment": 0.0 },
            "comments": [],
            "metrics": evaluation_metrics or {},
            # "confidence_scores": {"spam": 0.0, "toxic": 0.0, "positive": 0.0}, # Keep this commented out if not used
            "most_liked_comment": None # Send None if no comments
        }), 200

    df["clean"] = df["text"].apply(preprocess)
    inputs = tokenizer(df["clean"].tolist(), padding=True, truncation=True, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.sigmoid(outputs.logits).cpu().numpy()

    print("\n--- MODEL CALIBRATION STATS ---")
    print(f"  Spam     (Label 0) Max: {probs[:, 0].max():.4f} | Avg: {probs[:, 0].mean():.4f}")
    print(f"  Toxic    (Label 1) Max: {probs[:, 1].max():.4f} | Avg: {probs[:, 1].mean():.4f}")
    print(f"  Positive (Label 2) Max: {probs[:, 2].max():.4f} | Avg: {probs[:, 2].mean():.4f}")
    print("---------------------------------\n")

    for i, label in enumerate(LABELS):
        df[f"{label}_score"] = probs[:, i]

    df["toxic"] = (df["toxic_score"] > TOXIC_THRESHOLD).astype(int)
    df["spam"] = (df["spam_score"] > SPAM_THRESHOLD).astype(int)
    df["positive"] = (df["positive_score"] > POSITIVE_THRESHOLD).astype(int)

    df["avg_sentiment_score"] = df["text"].apply(get_polarity)

    total_comments = len(df)
    spam_count = int(df["spam"].sum())
    toxic_count = int(df["toxic"].sum())
    positive_count = int(df["positive"].sum())

    summary = {
        "total_comments": total_comments,
        "spam_count": spam_count, "spam_percent": round((spam_count / total_comments * 100), 2),
        "toxic_count": toxic_count, "toxic_percent": round((toxic_count / total_comments * 100), 2),
        "positive_count": positive_count, "positive_percent": round((positive_count / total_comments * 100), 2),
        "avg_sentiment": round(df["avg_sentiment_score"].mean(), 3)
    }

    # Calculate confidence scores (if needed later)
    # confidence_scores = {}
    # for label in LABELS:
    #     flagged_comments = df[df[label] == 1]
    #     confidence_scores[label] = flagged_comments[f"{label}_score"].mean() * 100 if not flagged_comments.empty else 0.0

    # Find most liked comment
    most_liked_comment_row = df.loc[df['likes'].idxmax()] if not df.empty and df['likes'].max() > 0 else None
    most_liked_comment = most_liked_comment_row.to_dict() if most_liked_comment_row is not None else None


    comments_to_send = df[[
        'author', 'text', 'likes', 'publishedAt', 'clean',
        'spam', 'toxic', 'positive', 'avg_sentiment_score'
    ]].to_dict(orient="records")

    # --- FIX: ADD most_liked_comment to the response ---
    return jsonify({
        "summary": summary,
        "comments": comments_to_send,
        "metrics": evaluation_metrics or {},
        # "confidence_scores": confidence_scores, # Keep commented out
        "most_liked_comment": most_liked_comment # <-- ADDED THIS KEY
    })

@app.route("/")
def home():
    return "YouTube Comment Analyzer Backend Running"

if __name__ == "__main__":
    # Ignore evaluate.py to prevent crashes on save
    app.run(debug=True, use_reloader=True, exclude_patterns=['evaluate.py'])

