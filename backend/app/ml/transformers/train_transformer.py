#!/usr/bin/env python3
"""Training script for transformer models"""
import pandas as pd
import numpy as np
import argparse
import logging
import torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Model configurations
MODEL_CONFIGS = {
    'deberta': 'microsoft/deberta-v3-base',
    'roberta': 'roberta-base'
}


def load_data(train_path: str, val_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and validation data"""
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    return train_df, val_df


def prepare_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare labels for training
    
    Using heuristic: high score + wiki links = salient
    BUT: Exclude trivial text (greetings, acknowledgments) from being labeled as important
    In production, use actual ProCIS annotations
    """
    import re
    
    # Base label: high score OR has wiki links
    base_label = ((df['score'].fillna(0) > 5) | (df['has_wiki_links'] == 1)).astype(int)
    
    # Exclude trivial text patterns (these should NOT be labeled as important)
    text_lower = df['segment_text'].fillna('').astype(str).str.lower().str.strip()
    word_count = text_lower.str.split().str.len()
    
    # Trivial patterns that should be excluded from positive labels
    trivial_patterns = [
        r'^(hi|hello|hey|ok|okay|yes|no|thanks|thank you|bye|goodbye)$',
        r'^(hi there|hello there|hey there|how are you|what\'?s up|sup)$',
        r'^(ok|okay|sure|yep|nope|alright|alrighty)$',
        r'^(lol|haha|hehe|wow|nice|cool|great|awesome)$',
    ]
    
    # Mark trivial text
    is_trivial = pd.Series([False] * len(df))
    for pattern in trivial_patterns:
        is_trivial |= text_lower.str.match(pattern, na=False)
    
    # Very short text (1-2 words) that are greetings/acknowledgments
    is_trivial |= (word_count <= 2) & (text_lower.str.len() < 15) & (
        text_lower.str.contains(r'^(hi|hello|hey|ok|okay|yes|no|thanks|bye)', regex=True, na=False)
    )
    
    # Trivial text should NOT be labeled as important, even if it has high score
    df['label'] = base_label & ~is_trivial
    
    trivial_count = is_trivial.sum()
    if trivial_count > 0:
        logger.info(f"Excluded {trivial_count:,} trivial text samples from positive labels")
    
    return df


def create_dataset(df: pd.DataFrame, tokenizer, max_length: int = 256) -> Dataset:
    """Create HuggingFace Dataset"""
    # Prepare data
    df = prepare_labels(df)
    df['text'] = df['segment_text'].fillna('')
    
    # Tokenize
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=max_length
        )
    
    # Convert to HF Dataset
    dataset = Dataset.from_pandas(df[['text', 'label']])
    dataset = dataset.map(tokenize_function, batched=True)
    dataset = dataset.remove_columns(['text'])
    dataset.set_format('torch')
    
    return dataset


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute evaluation metrics"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary'
    )
    acc = accuracy_score(labels, predictions)
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def compute_npdcg(df: pd.DataFrame, predictions: np.ndarray) -> float:
    """Compute normalized Proactive DCG
    
    Groups predictions by conversation and computes DCG based on ranking
    """
    df = df.copy()
    df['pred_score'] = predictions
    
    # Group by conversation
    dcg_scores = []
    for conv_id, group in df.groupby('conversation_id'):
        # Sort by predicted score (descending)
        sorted_group = group.sort_values('pred_score', ascending=False)
        
        # Compute DCG
        dcg = 0.0
        for i, (_, row) in enumerate(sorted_group.iterrows(), 1):
            relevance = row['label']  # Binary relevance
            dcg += relevance / np.log2(i + 1)
        
        # Compute ideal DCG
        ideal_sorted = group.sort_values('label', ascending=False)
        idcg = 0.0
        for i, (_, row) in enumerate(ideal_sorted.iterrows(), 1):
            relevance = row['label']
            idcg += relevance / np.log2(i + 1)
        
        # Normalized DCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        dcg_scores.append(ndcg)
    
    # Return average nDCG across all conversations
    return np.mean(dcg_scores) if dcg_scores else 0.0


def train_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5
):
    """Train transformer model"""
    logger.info(f"Training {model_name} model...")
    
    # Get model config
    model_path = MODEL_CONFIGS[model_name]
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=2
    )
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = create_dataset(train_df, tokenizer)
    val_dataset = create_dataset(val_df, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / 'checkpoints'),
        eval_strategy='epoch',
        save_strategy='epoch',
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        logging_dir=str(output_dir / 'logs'),
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Evaluate
    logger.info("Evaluating model...")
    eval_results = trainer.evaluate()
    
    # Compute npDCG
    logger.info("Computing npDCG...")
    predictions = trainer.predict(val_dataset)
    pred_scores = torch.softmax(torch.tensor(predictions.predictions), dim=1)[:, 1].numpy()
    val_df_labeled = prepare_labels(val_df)
    npdcg = compute_npdcg(val_df_labeled, pred_scores)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
    logger.info(f"Precision: {eval_results['eval_precision']:.4f}")
    logger.info(f"Recall: {eval_results['eval_recall']:.4f}")
    logger.info(f"F1-Score: {eval_results['eval_f1']:.4f}")
    logger.info(f"npDCG: {npdcg:.4f}")
    logger.info(f"{'='*50}\n")
    
    # Save model
    logger.info(f"Saving model to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save metrics
    metrics = {
        **eval_results,
        'npdcg': npdcg
    }
    import json
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return metrics


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train transformer models')
    parser.add_argument('--train', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--val', type=str, required=True, help='Path to validation CSV')
    parser.add_argument('--model', type=str, required=True, choices=['deberta', 'roberta'],
                       help='Model to train')
    parser.add_argument('--outdir', type=str, default='app/models', help='Output directory')
    parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    
    args = parser.parse_args()
    
    # Check for GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    if device == 'cpu':
        logger.warning("WARNING: Training on CPU will be very slow. GPU recommended.")
    
    # Load data
    logger.info("Loading data...")
    train_df, val_df = load_data(args.train, args.val)
    logger.info(f"Training samples: {len(train_df)}")
    logger.info(f"Validation samples: {len(val_df)}")
    
    # Create output directory
    output_dir = Path(args.outdir) / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Train model
    metrics = train_model(
        args.model,
        train_df,
        val_df,
        output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )
    
    logger.info("Training complete!")


if __name__ == '__main__':
    main()
