import os
import pandas as pd

from datasets import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.model_selection import train_test_split

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
data_path = os.path.join(BASE_DIR, "data", "raw", "IMDB Dataset.csv")

df = pd.read_csv(data_path)

# Encode labels
df['label'] = df['sentiment'].apply(
    lambda x: 1 if x == 'positive' else 0
)

# Small subset for faster training
df = df.sample(5000, random_state=42)

# Split dataset
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

# Convert to Hugging Face datasets
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained(
    'distilbert-base-uncased'
)

# Tokenization function
def tokenize(batch):
    return tokenizer(
        batch['review'],
        padding=True,
        truncation=True
    )

# Apply tokenization
train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# Load model
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',
    num_labels=2
)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_steps=10,
    save_total_limit=1
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# Train model
trainer.train()

# Save model
model.save_pretrained("models/distilbert_model")

tokenizer.save_pretrained("models/distilbert_model")

print("DistilBERT model saved successfully.")