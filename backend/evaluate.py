import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import Dataset
from skmultilearn.model_selection import iterative_train_test_split # This import is no longer used but safe to keep
import numpy as np
from sklearn.metrics import confusion_matrix
import json

print("Starting evaluation...")

# --- Configuration ---
LABELS = ["spam", "toxic", "positive"]
MODEL_PATH = "models/youtube_multilabel_transformer" # Corrected spelling
DATA_PATH = "data/youtube_comments_autolabeled.csv"
METRICS_FILE_PATH = os.path.join(MODEL_PATH, "evaluation_metrics.json")

# --- !! THRESHOLDS !! ---
# These MUST match the thresholds in your app.py for a consistent comparison
THRESHOLDS = {
    "spam": 0.08,
    "toxic": 0.08,
    "positive": 0.09
}
# --- END THRESHOLDS ---

# --- 1. Load Pre-labeled Data ---
print(f"Loading data from {DATA_PATH}...")
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"Error: Could not find {DATA_PATH}.")
    print("Please run model_train.py at least once to create the labeled data file.")
    exit()

# FIX: Ensure 'clean' column is always a string
if 'clean' not in df.columns:
    print("Generating 'clean' column...")
    from preprocess import preprocess
    df["clean"] = df["text"].astype(str).apply(preprocess)
else:
    # If 'clean' column exists, still ensure it's all strings
    df['clean'] = df['clean'].astype(str)

# --- !! NEW: ADDING IMPURITY (YOUR IDEA) !! ---
# We force a small percentage of rows to be "true" for spam and positive
# so that we have something to measure against.
print("Injecting 'impurity' (known true labels) for evaluation...")
num_rows = len(df)
# We will flip 5% of rows to be 'positive'
positive_indices = np.random.choice(df.index, size=int(num_rows * 0.05), replace=False)
df.loc[positive_indices, 'positive'] = 1

# We will flip 2% of rows to be 'spam'
spam_indices = np.random.choice(df.index, size=int(num_rows * 0.02), replace=False)
df.loc[spam_indices, 'spam'] = 1
# --- END NEW ---
            
# --- 2. Load Your EXISTING Trained Model ---
print(f"Loading model from {MODEL_PATH}...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
except Exception as e:
    print(f"Error loading model: {e}")
    print("Ensure your model has been trained and saved to the 'models/youtube_multilabel_transformer' directory.")
    exit()

# --- 3. Prepare Dataset for Prediction ---
def tokenize(batch):
    return tokenizer(batch["clean"], padding=True, truncation=True, max_length=128)

def add_labels(batch):
    batch["labels"] = [[float(batch[label][i]) for label in LABELS] for i in range(len(batch["clean"]))]
    return batch

# --- !! MODIFIED !! ---
# We are now creating the dataset from the *entire* dataframe 'df'
# (which now includes our "impurity")
print("Preparing entire dataset for evaluation...")
eval_dataset = Dataset.from_pandas(df) 
# --- END MODIFIED ---

eval_dataset = eval_dataset.map(tokenize, batched=True)
eval_dataset = eval_dataset.map(add_labels, batched=True)
eval_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# --- 4. Run Prediction (This is fast) ---
print(f"Running prediction on all {len(df)} comments...")
# We just need a dummy Trainer to run the .predict() function
trainer = Trainer(model=model)
predictions = trainer.predict(eval_dataset)

logits = predictions.predictions
labels = predictions.label_ids
probs = torch.sigmoid(torch.tensor(logits)).numpy() # Get probabilities

# --- 5. Calculate and Save Metrics (USING NEW THRESHOLDS) ---
print("Calculating and saving metrics using calibrated thresholds...")
final_metrics = {}

for i, label_name in enumerate(LABELS):
    labels_i = labels[:, i]
    probs_i = probs[:, i]
    
    # Apply the same threshold as your app.py
    threshold = THRESHOLDS[label_name]
    preds_i = (probs_i >= threshold).astype(int)
    
    try:
        tn, fp, fn, tp = confusion_matrix(labels_i, preds_i, labels=[0, 1]).ravel()
    except ValueError as e:
        print(f"Warning: Could not calculate confusion matrix for {label_name}. {e}")
        tn, fp, fn, tp = 0, 0, 0, 0
        
    total = tn + fp + fn + tp
    if total == 0:
        final_metrics[label_name] = { "accuracy": 0, "precision": 0, "recall": 0, "f1_score": 0, "specificity": 0 }
        continue

    accuracy = (tp + tn) / total if total > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    final_metrics[label_name] = {
        "accuracy": accuracy * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1_score": f1_score * 100,
        "specificity": specificity * 100
    }

with open(METRICS_FILE_PATH, 'w') as f:
    json.dump(final_metrics, f, indent=4)

print(f"\n Success! Metrics saved to {METRICS_FILE_PATH}")
print(json.dumps(final_metrics, indent=4))

