import os
import pandas as pd
import torch
from preprocess import preprocess
from youtube_comments_fetcher import get_video_comments
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from skmultilearn.model_selection import iterative_train_test_split
import numpy as np

VIDEOS = [
    "https://youtu.be/5VavRiIayHA?si=xXEpFCYMP9XJnVcM",
    "https://youtube.com/shorts/9hHuKiociLY?si=fhxK61BYWdv37gdY",
    "https://youtu.be/IBqwNKCmDFY?si=BRArX-fAT4BqzvaL",
    "https://youtube.com/shorts/-QCKCpWLChU?si=GenicdS1gs5dAAXL",
    "https://youtube.com/shorts/fa9BnrhSNFA?si=6PfmsUeU53xMwGgO",
    "https://youtube.com/shorts/Dgufv6H_O_0?si=peZArFe0dXGmfuTE",
    "https://youtube.com/shorts/S14Lu4Po1-0?si=Uc4jnnXJ--cFoRo3",
    "https://youtu.be/dYkBQB6p23o?si=A6ov6Deb3OlTAwHd",
    "https://youtu.be/M40W0yAgKRk?si=mekSm2UpizsW3Fr7"
]
MODEL_OUT = "models/youtube_multilabel_transformer"
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

LABELS = ["spam", "toxic", "positive"]

dfs = []
for vid in VIDEOS:
    print(f"Fetching comments for: {vid}")
    df_video = get_video_comments(vid, max_results=500)
    df_video["source_video"] = vid
    dfs.append(df_video)

df = pd.concat(dfs, ignore_index=True)
print(f"Fetched {len(df)} comments")

df.to_csv("data/youtube_comments_raw.csv", index=False)
print("Saved raw comments")

df["clean"] = df["text"].astype(str).apply(preprocess)
df.to_csv("data/youtube_comments_clean.csv", index=False)

df["clean"] = df["text"].astype(str).apply(preprocess)
df.to_csv("data/youtube_comments_clean.csv", index=False)

# ========== AUTO-LABELING STARTS HERE ==========
from transformers import pipeline
import tqdm

# Load pre-trained classification models
print("Loading auto-labeling pipelines...")
toxic_pipe = pipeline("text-classification", model="unitary/toxic-bert", truncation=True)
sentiment_pipe = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment", truncation=True)
spam_pipe = pipeline("text-classification", model="mrm8488/bert-tiny-finetuned-sms-spam-detection", truncation=True)

# Add placeholder columns
df["toxic_score"] = 0.0
df["sentiment"] = ""
df["spam_score"] = 0.0

print("Auto-labelling comments...")
for i, text in tqdm.tqdm(enumerate(df["clean"]), total=len(df)):
    try:
        # Toxicity
        tox_pred = toxic_pipe(text[:512])[0]
        df.loc[i, "toxic_score"] = tox_pred["score"] if tox_pred["label"].lower() == "toxic" else 0.0

        # Sentiment
        sent_pred = sentiment_pipe(text[:512])[0]
        df.loc[i, "sentiment"] = sent_pred["label"]

        # Spam
        spam_pred = spam_pipe(text[:512])[0]
        df.loc[i, "spam_score"] = spam_pred["score"] if spam_pred["label"].lower() == "spam" else 0.0

    except Exception as e:
        print(f"Error on row {i}: {e}")

# Convert model outputs into final binary labels
df["spam"] = (df["spam_score"] > 0.6).astype(int)
df["toxic"] = (df["toxic_score"] > 0.5).astype(int)
df["positive"] = (df["sentiment"].str.lower() == "positive").astype(int)

# Save this labeled dataset
df.to_csv("data/youtube_comments_autolabeled.csv", index=False)
print(" Auto-labeled dataset saved to data/youtube_comments_autolabeled.csv")
# ========== AUTO-LABELING ENDS HERE ==========


X_dummy = np.arange(len(df)).reshape(-1,1)
y = df[LABELS].values
X_train_idx, y_train, X_val_idx, y_val = iterative_train_test_split(X_dummy, y, test_size=0.15)

train_df = df.iloc[X_train_idx.flatten()]
val_df = df.iloc[X_val_idx.flatten()]

MODEL_NAME = "unitary/toxic-bert"
num_labels = len(LABELS)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    ignore_mismatched_sizes=True
)

def tokenize(batch):
    return tokenizer(batch["clean"], padding=True, truncation=True, max_length=128)

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)
train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

# Convert labels to list of floats for multi-label classification
def add_labels(batch):
    batch["labels"] = [
        [float(batch[label][i]) for label in LABELS] for i in range(len(batch["clean"]))
    ]
    return batch


train_dataset = train_dataset.map(add_labels, batched=True)
val_dataset = val_dataset.map(add_labels, batched=True)

# Set format for PyTorch tensors
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

training_args = TrainingArguments(
    output_dir="./models",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    learning_rate=2e-5,
    logging_dir="./logs",
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    save_total_limit=2
)

def compute_metrics(eval_pred):
    from sklearn.metrics import f1_score
    logits, labels = eval_pred
    preds = (torch.sigmoid(torch.tensor(logits)) >= 0.5).int().numpy()
    return {"f1": f1_score(labels, preds, average="macro")}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

trainer.train()
trainer.save_model(MODEL_OUT)
print(f" Model saved at {MODEL_OUT}")