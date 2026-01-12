#!/usr/bin/env python3
"""Training script for classical ML models"""
import pandas as pd
import numpy as np
import argparse
import joblib
import logging
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from typing import Tuple
from tqdm import tqdm
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_data(train_path: str, val_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and validation data"""
    logger.info(f"Loading training data from {train_path}...")
    with tqdm(total=1, desc="Loading train.csv") as pbar:
        train_df = pd.read_csv(train_path)
        pbar.update(1)
    
    logger.info(f"Loading validation data from {val_path}...")
    with tqdm(total=1, desc="Loading dev.csv") as pbar:
        val_df = pd.read_csv(val_path)
        pbar.update(1)
    
    return train_df, val_df


def create_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create feature matrix from dataframe with enhanced features
    
    Features:
    - TF-IDF on segment_text
    - Positional features (position, position_normalized, is_first, is_last)
    - Metadata features (thread_length, text_length, has_wiki_links, num_wiki_links)
    - Enhanced features (score normalized, text statistics, etc.)
    """
    # Text features with TF-IDF
    text_features = df['segment_text'].fillna('')
    
    # Enhanced numeric features
    score = df['score'].fillna(0).values
    score_normalized = (score - score.min()) / (score.max() - score.min() + 1e-8)  # Normalize score
    
    # Text statistics
    text_length = df['text_length'].fillna(0).values
    word_count = text_features.str.split().str.len().fillna(0).values
    avg_word_length = np.where(word_count > 0, text_length / (word_count + 1e-8), 0)
    
    # Positional and metadata features
    # NOTE: Removed data leakage features:
    # - has_wiki_links, num_wiki_links (used to create labels)
    # - score, score_normalized (used to create labels)
    numeric_features = np.column_stack([
        df['position_normalized'].fillna(0.5).values,
        df['is_first'].fillna(0).values,
        df['is_last'].fillna(0).values,
        df['thread_length'].fillna(1).values,
        text_length,
        # REMOVED: has_wiki_links, num_wiki_links (data leakage - used in label creation)
        # REMOVED: score_normalized (data leakage - score used in label creation)
        word_count,  # Word count
        avg_word_length,  # Average word length
        np.log1p(text_length),  # Log of text length (handles long texts better)
    ])
    
    # Better label creation: use median-based threshold + wiki links
    # BUT: Exclude trivial text (greetings, acknowledgments) from being labeled as important
    # This prevents models from learning that trivial text can be important
    median_score = df['score'].median()
    base_labels = ((df['score'].fillna(0) > median_score) | (df['has_wiki_links'] == 1)).astype(int)
    
    # Exclude trivial text patterns
    import re
    text_lower = df['segment_text'].fillna('').astype(str).str.lower().str.strip()
    word_count = text_lower.str.split().str.len()
    
    trivial_patterns = [
        r'^(hi|hello|hey|ok|okay|yes|no|thanks|thank you|bye|goodbye)$',
        r'^(hi there|hello there|hey there|how are you|what\'?s up|sup)$',
        r'^(ok|okay|sure|yep|nope|alright|alrighty)$',
        r'^(lol|haha|hehe|wow|nice|cool|great|awesome)$',
    ]
    
    is_trivial = pd.Series([False] * len(df))
    for pattern in trivial_patterns:
        is_trivial |= text_lower.str.match(pattern, na=False)
    
    # Very short text (1-2 words) that are greetings/acknowledgments
    is_trivial |= (word_count <= 2) & (text_lower.str.len() < 15) & (
        text_lower.str.contains(r'^(hi|hello|hey|ok|okay|yes|no|thanks|bye)', regex=True, na=False)
    )
    
    # Trivial text should NOT be labeled as important
    labels = (base_labels & ~is_trivial).astype(int).values
    
    trivial_count = is_trivial.sum()
    if trivial_count > 0:
        logger.info(f"Excluded {trivial_count:,} trivial text samples from positive labels during training")
    
    logger.info(f"Label distribution: {np.bincount(labels)} (0=not important, 1=important)")
    logger.info(f"Using median score threshold: {median_score:.2f}")
    
    return text_features, numeric_features, labels


def create_tfidf_pipeline(max_features: int = 5000) -> TfidfVectorizer:
    """Create TF-IDF vectorizer"""
    return TfidfVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.8,
        ngram_range=(1, 2),
        stop_words='english'
    )


def train_logistic_regression(
    X_train_text, X_train_numeric, y_train,
    X_val_text, X_val_numeric, y_val,
    model_path: str
):
    """Train Logistic Regression model"""
    logger.info("\n" + "="*60)
    logger.info("Training Logistic Regression...")
    logger.info("="*60)
    
    # Create TF-IDF features
    logger.info("Creating TF-IDF features...")
    with tqdm(total=2, desc="TF-IDF vectorization") as pbar:
        tfidf = create_tfidf_pipeline()
        X_train_tfidf = tfidf.fit_transform(X_train_text)
        pbar.update(1)
        X_val_tfidf = tfidf.transform(X_val_text)
        pbar.update(1)
    
    # Combine TF-IDF with numeric features
    logger.info("Combining features...")
    with tqdm(total=2, desc="Feature combination") as pbar:
        X_train_combined = np.hstack([X_train_tfidf.toarray(), X_train_numeric])
        pbar.update(1)
        X_val_combined = np.hstack([X_val_tfidf.toarray(), X_val_numeric])
        pbar.update(1)
    
    logger.info(f"Training data shape: {X_train_combined.shape}")
    logger.info(f"Validation data shape: {X_val_combined.shape}")
    
    # Train model with improved hyperparameters
    logger.info("Training Logistic Regression model (this may take a while)...")
    model = LogisticRegression(
        max_iter=2000,  # More iterations for convergence
        class_weight='balanced',
        random_state=42,
        C=1.0,  # Regularization strength
        solver='lbfgs'  # Better for large datasets
    )
    
    start_time = time.time()
    with tqdm(total=1, desc="Training model", bar_format='{desc}: {elapsed}') as pbar:
        model.fit(X_train_combined, y_train)
        pbar.update(1)
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    
    # Evaluate
    logger.info("Evaluating model...")
    with tqdm(total=1, desc="Making predictions") as pbar:
        y_pred = model.predict(X_val_combined)
        pbar.update(1)
    
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    logger.info(f"\n{'='*60}")
    logger.info("Logistic Regression Results:")
    logger.info(f"{'='*60}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"{'='*60}\n")
    
    # Save model and vectorizer
    logger.info("Saving model...")
    with tqdm(total=1, desc="Saving to disk") as pbar:
        model_data = {
            'model': model,
            'tfidf': tfidf,
            'metrics': {'precision': precision, 'recall': recall, 'f1': f1}
        }
        joblib.dump(model_data, model_path)
        pbar.update(1)
    logger.info(f"✅ Model saved to {model_path}")
    
    return model_data, precision, recall, f1


def train_random_forest(
    X_train_text, X_train_numeric, y_train,
    X_val_text, X_val_numeric, y_val,
    model_path: str
):
    """Train Random Forest model"""
    logger.info("\n" + "="*60)
    logger.info("Training Random Forest...")
    logger.info("="*60)
    
    # Create TF-IDF features
    logger.info("Creating TF-IDF features...")
    with tqdm(total=2, desc="TF-IDF vectorization") as pbar:
        tfidf = create_tfidf_pipeline(max_features=1000)  # Fewer features for RF
        X_train_tfidf = tfidf.fit_transform(X_train_text)
        pbar.update(1)
        X_val_tfidf = tfidf.transform(X_val_text)
        pbar.update(1)
    
    # Combine TF-IDF with numeric features
    logger.info("Combining features...")
    with tqdm(total=2, desc="Feature combination") as pbar:
        X_train_combined = np.hstack([X_train_tfidf.toarray(), X_train_numeric])
        pbar.update(1)
        X_val_combined = np.hstack([X_val_tfidf.toarray(), X_val_numeric])
        pbar.update(1)
    
    logger.info(f"Training data shape: {X_train_combined.shape}")
    logger.info(f"Validation data shape: {X_val_combined.shape}")
    
    # Train model with improved hyperparameters
    logger.info("Training Random Forest model (this may take a while)...")
    logger.info("Building 200 trees...")
    model = RandomForestClassifier(
        n_estimators=200,  # More trees for better performance
        max_depth=15,  # Deeper trees
        min_samples_split=5,  # Prevent overfitting
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    start_time = time.time()
    with tqdm(total=200, desc="Training trees", unit="tree", bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
        model.fit(X_train_combined, y_train)
        pbar.update(200)  # Update to show completion
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    
    # Evaluate
    logger.info("Evaluating model...")
    with tqdm(total=1, desc="Making predictions") as pbar:
        y_pred = model.predict(X_val_combined)
        pbar.update(1)
    
    precision = precision_score(y_val, y_pred)
    recall = recall_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    
    logger.info(f"\n{'='*60}")
    logger.info("Random Forest Results:")
    logger.info(f"{'='*60}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"{'='*60}\n")
    
    # Save model and vectorizer
    logger.info("Saving model...")
    with tqdm(total=1, desc="Saving to disk") as pbar:
        model_data = {
            'model': model,
            'tfidf': tfidf,
            'metrics': {'precision': precision, 'recall': recall, 'f1': f1}
        }
        joblib.dump(model_data, model_path)
        pbar.update(1)
    logger.info(f"✅ Model saved to {model_path}")
    
    return model_data, precision, recall, f1


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train classical ML models')
    parser.add_argument('--data', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--val', type=str, default=None, help='Path to validation CSV')
    parser.add_argument('--outdir', type=str, default='app/models', help='Output directory')
    
    args = parser.parse_args()
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # If no validation set, split from training
    if args.val:
        train_df, val_df = load_data(args.data, args.val)
    else:
        logger.info("No validation set provided, splitting training data...")
        df = pd.read_csv(args.data)
        split_idx = int(len(df) * 0.8)
        train_df = df[:split_idx]
        val_df = df[split_idx:]
    
    logger.info(f"\n{'='*60}")
    logger.info("Dataset Summary:")
    logger.info(f"{'='*60}")
    logger.info(f"Training samples:   {len(train_df):,}")
    logger.info(f"Validation samples: {len(val_df):,}")
    logger.info(f"{'='*60}\n")
    
    # Create features
    logger.info("Creating features from data...")
    with tqdm(total=2, desc="Feature extraction") as pbar:
        X_train_text, X_train_numeric, y_train = create_features(train_df)
        pbar.update(1)
        X_val_text, X_val_numeric, y_val = create_features(val_df)
        pbar.update(1)
    
    # Train Logistic Regression
    logger.info("\n" + "="*50)
    train_logistic_regression(
        X_train_text, X_train_numeric, y_train,
        X_val_text, X_val_numeric, y_val,
        outdir / 'logistic.pkl'
    )
    
    # Train Random Forest
    logger.info("\n" + "="*50)
    train_random_forest(
        X_train_text, X_train_numeric, y_train,
        X_val_text, X_val_numeric, y_val,
        outdir / 'random_forest.pkl'
    )
    
    logger.info("\n" + "="*50)
    logger.info("Training complete!")


if __name__ == '__main__':
    main()
