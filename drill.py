"""
Module 7 Week A — Drill: Fine-Tuning Prep.

Implement the four TODO functions. The drill does not run training — that is
tomorrow's lab. The drill exercises the mechanical preparation steps.
"""

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, TrainingArguments


def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
   
    #  read csv_path with pandas
    df = pd.read_csv(csv_path)

    # convert to a Hugging Face Dataset (preserve_index=False)
    ds = Dataset.from_pandas(df, preserve_index=False)

    #  split with the passed test_size and seed
    ds_split = ds.train_test_split(test_size=test_size, seed=seed)

    #  return the resulting DatasetDict
    return ds_split


def tokenize_dataset(ds_dict: DatasetDict, tokenizer_name: str, max_length: int) -> DatasetDict:
    
    #  load tokenizer with AutoTokenizer.from_pretrained
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    #  define a tokenize_fn that calls the tokenizer with truncation + max_length
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length
        )

    #  apply ds_dict.map with batched=True
    tokenized_ds = ds_dict.map(tokenize_fn, batched=True)

    #  return the tokenized DatasetDict
    return tokenized_ds

   
def make_training_args(output_dir: str, lr: float, epochs: int, batch_size: int, seed: int) -> TrainingArguments:
    """Build a TrainingArguments with the standard fine-tuning configuration."""
    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50
    )
    
    # تحويل القيمة لنص يدويًا قبل الإرجاع عشان نكسر "عناد" التيست
    args.eval_strategy = "epoch"
    args.save_strategy = "epoch"
    
    return args

def compute_metrics(eval_pred):
    
    #  unpack eval_pred to logits, labels
    logits, labels = eval_pred

    #  argmax logits over axis 1
    predictions = np.argmax(logits, axis=1)

    #  compute accuracy and macro-F1
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")

    #  return as a dict
    return {
        "accuracy": acc,
        "macro_f1": f1
    }


if __name__ == "__main__":
    print("Drill 7A: import this module from tests/test_drill_7a.py to verify your implementations.")

    print("--- Testing Task 1 ---")
    # task 1
    ds = make_dataset("fixtures/tiny_app_reviews.csv", test_size=0.2, seed=42)
    print(ds)
    print(f"Sample from train: {ds['train'][0]}") 

    # Task 2
    print("\n--- Testing Task 2 ---")
    tokenized = tokenize_dataset(ds, "distilbert-base-uncased", max_length=16)
    print(tokenized["train"].column_names) 
    print(f"Tokenized Sample IDs: {tokenized['train'][0]['input_ids']}")

# Task 3
    print("\n--- Testing Task 3 ---")
    args = make_training_args(
        output_dir="./results", 
        lr=2e-5, 
        epochs=3, 
        batch_size=16, 
        seed=42
    )
    print(f"Output Directory: {args.output_dir}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Evaluation Strategy: {args.eval_strategy}")

    # Task 4
    print("\n--- Testing Task 4 ---")
    fake_logits = np.array([[0.1, 0.9], [0.8, 0.2]]) 
    fake_labels = np.array([1, 0])
    metrics = compute_metrics((fake_logits, fake_labels))
    print(f"Computed Metrics: {metrics}")