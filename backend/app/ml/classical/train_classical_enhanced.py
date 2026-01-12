#!/usr/bin/env python3
"""Enhanced training script for classical ML models - Target: 60%+ F1"""
import pandas as pd
import numpy as np
import argparse
import joblib
import logging
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from typing import Tuple
from tqdm import tqdm
import time
import warnings
warnings.filterwarnings('ignore')

# Try to import advanced models
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️  LightGBM not available. Install with: pip install lightgbm")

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


def create_enhanced_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create enhanced feature matrix with more sophisticated features
    
    Enhanced Features:
    - TF-IDF on segment_text (with better parameters)
    - Positional features (position, position_normalized, is_first, is_last)
    - Metadata features (thread_length, text_length, has_wiki_links, num_wiki_links)
    - Score features (raw, normalized, percentile)
    - Text statistics (word_count, avg_word_length, sentence_count, etc.)
    - Content quality indicators (question marks, exclamation, numbers, etc.)
    - Interaction features (position * score, length * wiki_links, etc.)
    """
    # Text features
    text_features = df['segment_text'].fillna('')
    
    # Score features (multiple representations)
    score = df['score'].fillna(0).values
    score_normalized = (score - score.min()) / (score.max() - score.min() + 1e-8)
    score_percentile = np.percentile(score, [25, 50, 75])
    score_above_median = (score > np.median(score)).astype(int)
    score_above_75th = (score > score_percentile[2]).astype(int)
    
    # Text statistics
    text_length = df['text_length'].fillna(0).values
    word_count = text_features.str.split().str.len().fillna(0).values
    avg_word_length = np.where(word_count > 0, text_length / (word_count + 1e-8), 0)
    
    # Sentence count (approximate)
    sentence_count = text_features.str.count(r'[.!?]+').fillna(0).values
    avg_sentence_length = np.where(sentence_count > 0, word_count / (sentence_count + 1e-8), word_count)
    
    # Content quality indicators
    has_question = text_features.str.contains(r'\?', regex=True, na=False).astype(int).values
    has_exclamation = text_features.str.contains(r'!', regex=True, na=False).astype(int).values
    has_numbers = text_features.str.contains(r'\d', regex=True, na=False).astype(int).values
    has_caps = text_features.str.contains(r'[A-Z]{2,}', regex=True, na=False).astype(int).values  # Acronyms
    
    # Positional and metadata features
    position_norm = df['position_normalized'].fillna(0.5).values
    is_first = df['is_first'].fillna(0).values
    is_last = df['is_last'].fillna(0).values
    thread_length = df['thread_length'].fillna(1).values
    has_wiki = df['has_wiki_links'].fillna(0).values
    num_wiki = df['num_wiki_links'].fillna(0).values
    
    # Interaction features (combinations that might be important)
    position_score_interaction = position_norm * score_normalized
    length_wiki_interaction = text_length * (num_wiki + 1) / 1000  # Normalized
    position_length_interaction = position_norm * (text_length / 1000)  # Normalized
    
    # Relative features
    relative_position = position_norm * thread_length
    text_density = word_count / (thread_length + 1)  # Words per turn in thread
    
    # Build comprehensive feature matrix
    # NOTE: Removed data leakage features:
    # - has_wiki, num_wiki (used to create labels)
    # - score_normalized, score_above_median, score_above_75th (score used in label creation)
    # - position_score_interaction, length_wiki_interaction (depend on leaky features)
    numeric_features = np.column_stack([
        # Positional
        position_norm,
        is_first,
        is_last,
        relative_position,
        
        # Thread metadata
        thread_length,
        text_density,
        
        # Text length features
        text_length,
        word_count,
        sentence_count,
        avg_word_length,
        avg_sentence_length,
        np.log1p(text_length),  # Log transform for long texts
        np.log1p(word_count),
        
        # REMOVED: Wiki link features (data leakage - used in label creation)
        # has_wiki, num_wiki, length_wiki_interaction,
        
        # REMOVED: Score features (data leakage - score used in label creation)
        # score_normalized, score_above_median, score_above_75th, position_score_interaction,
        
        # Content quality
        has_question,
        has_exclamation,
        has_numbers,
        has_caps,
        
        # Position-length interaction
        position_length_interaction,
    ])
    
    # Better label creation: use percentile-based threshold
    # This creates more balanced labels than median
    percentile_75 = df['score'].quantile(0.75)
    labels = ((df['score'].fillna(0) > percentile_75) | (df['has_wiki_links'] == 1)).astype(int).values
    
    logger.info(f"Label distribution: {np.bincount(labels)} (0=not important, 1=important)")
    logger.info(f"Positive class: {np.sum(labels)} / {len(labels)} ({100*np.sum(labels)/len(labels):.1f}%)")
    logger.info(f"Using 75th percentile threshold: {percentile_75:.2f}")
    
    return text_features, numeric_features, labels


def create_tfidf_pipeline(max_features: int = 10000, ngram_range=(1, 3)) -> TfidfVectorizer:
    """Create enhanced TF-IDF vectorizer with better parameters"""
    return TfidfVectorizer(
        max_features=max_features,
        min_df=3,  # Minimum document frequency
        max_df=0.7,  # Maximum document frequency (remove very common words)
        ngram_range=ngram_range,  # Unigrams, bigrams, trigrams
        stop_words='english',
        sublinear_tf=True,  # Apply sublinear tf scaling
        norm='l2'  # L2 normalization
    )


def train_logistic_regression(
    X_train_text, X_train_numeric, y_train,
    X_val_text, X_val_numeric, y_val,
    model_path: str
):
    """Train enhanced Logistic Regression model"""
    logger.info("\n" + "="*60)
    logger.info("Training Enhanced Logistic Regression...")
    logger.info("="*60)
    
    # Create TF-IDF features
    logger.info("Creating TF-IDF features...")
    with tqdm(total=2, desc="TF-IDF vectorization") as pbar:
        tfidf = create_tfidf_pipeline(max_features=10000, ngram_range=(1, 3))
        X_train_tfidf = tfidf.fit_transform(X_train_text)
        pbar.update(1)
        X_val_tfidf = tfidf.transform(X_val_text)
        pbar.update(1)
    
    # Scale numeric features
    logger.info("Scaling numeric features...")
    scaler = StandardScaler()
    X_train_numeric_scaled = scaler.fit_transform(X_train_numeric)
    X_val_numeric_scaled = scaler.transform(X_val_numeric)
    
    # Combine features
    logger.info("Combining features...")
    with tqdm(total=2, desc="Feature combination") as pbar:
        X_train_combined = np.hstack([X_train_tfidf.toarray(), X_train_numeric_scaled])
        pbar.update(1)
        X_val_combined = np.hstack([X_val_tfidf.toarray(), X_val_numeric_scaled])
        pbar.update(1)
    
    logger.info(f"Training data shape: {X_train_combined.shape}")
    logger.info(f"Validation data shape: {X_val_combined.shape}")
    
    # Train with optimized hyperparameters
    logger.info("Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=3000,
        class_weight='balanced',
        random_state=42,
        C=0.5,  # Slightly more regularization
        solver='lbfgs',
        multi_class='ovr',
        n_jobs=-1
    )
    
    start_time = time.time()
    with tqdm(total=1, desc="Training model") as pbar:
        model.fit(X_train_combined, y_train)
        pbar.update(1)
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    
    # Evaluate
    logger.info("Evaluating model...")
    with tqdm(total=1, desc="Making predictions") as pbar:
        y_pred = model.predict(X_val_combined)
        y_pred_proba = model.predict_proba(X_val_combined)[:, 1]
        pbar.update(1)
    
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    logger.info(f"\n{'='*60}")
    logger.info("Logistic Regression Results:")
    logger.info(f"{'='*60}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"{'='*60}\n")
    
    # Save model
    logger.info("Saving model...")
    with tqdm(total=1, desc="Saving to disk") as pbar:
        model_data = {
            'model': model,
            'tfidf': tfidf,
            'scaler': scaler,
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
    """Train enhanced Random Forest model"""
    logger.info("\n" + "="*60)
    logger.info("Training Enhanced Random Forest...")
    logger.info("="*60)
    
    # Create TF-IDF features (fewer for RF)
    logger.info("Creating TF-IDF features...")
    with tqdm(total=2, desc="TF-IDF vectorization") as pbar:
        tfidf = create_tfidf_pipeline(max_features=5000, ngram_range=(1, 2))
        X_train_tfidf = tfidf.fit_transform(X_train_text)
        pbar.update(1)
        X_val_tfidf = tfidf.transform(X_val_text)
        pbar.update(1)
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train_numeric_scaled = scaler.fit_transform(X_train_numeric)
    X_val_numeric_scaled = scaler.transform(X_val_numeric)
    
    # Combine features
    logger.info("Combining features...")
    with tqdm(total=2, desc="Feature combination") as pbar:
        X_train_combined = np.hstack([X_train_tfidf.toarray(), X_train_numeric_scaled])
        pbar.update(1)
        X_val_combined = np.hstack([X_val_tfidf.toarray(), X_val_numeric_scaled])
        pbar.update(1)
    
    logger.info(f"Training data shape: {X_train_combined.shape}")
    
    # Train with optimized hyperparameters
    logger.info("Training Random Forest model (300 trees)...")
    model = RandomForestClassifier(
        n_estimators=300,  # More trees
        max_depth=20,  # Deeper trees
        min_samples_split=10,  # Prevent overfitting
        min_samples_leaf=4,
        max_features='sqrt',  # Use sqrt of features
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    start_time = time.time()
    model.fit(X_train_combined, y_train)
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    
    # Evaluate
    logger.info("Evaluating model...")
    y_pred = model.predict(X_val_combined)
    
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    logger.info(f"\n{'='*60}")
    logger.info("Random Forest Results:")
    logger.info(f"{'='*60}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"{'='*60}\n")
    
    # Save model
    logger.info("Saving model...")
    model_data = {
        'model': model,
        'tfidf': tfidf,
        'scaler': scaler,
        'metrics': {'precision': precision, 'recall': recall, 'f1': f1}
    }
    joblib.dump(model_data, model_path)
    logger.info(f"✅ Model saved to {model_path}")
    
    return model_data, precision, recall, f1


def train_xgboost(
    X_train_text, X_train_numeric, y_train,
    X_val_text, X_val_numeric, y_val,
    model_path: str
):
    """Train XGBoost model (if available)"""
    if not XGBOOST_AVAILABLE:
        logger.warning("XGBoost not available, skipping...")
        return None, 0, 0, 0
    
    logger.info("\n" + "="*60)
    logger.info("Training XGBoost...")
    logger.info("="*60)
    
    # Create TF-IDF features
    logger.info("Creating TF-IDF features...")
    tfidf = create_tfidf_pipeline(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train_text)
    X_val_tfidf = tfidf.transform(X_val_text)
    
    # Scale numeric features
    scaler = StandardScaler()
    X_train_numeric_scaled = scaler.fit_transform(X_train_numeric)
    X_val_numeric_scaled = scaler.transform(X_val_numeric)
    
    # Combine features
    X_train_combined = np.hstack([X_train_tfidf.toarray(), X_train_numeric_scaled])
    X_val_combined = np.hstack([X_val_tfidf.toarray(), X_val_numeric_scaled])
    
    logger.info(f"Training data shape: {X_train_combined.shape}")
    
    # Train XGBoost
    logger.info("Training XGBoost model...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]) if np.sum(y_train) > 0 else 1,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss',
        verbosity=0
    )
    
    start_time = time.time()
    model.fit(X_train_combined, y_train)
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.2f} seconds ({training_time/60:.1f} minutes)")
    
    # Evaluate
    y_pred = model.predict(X_val_combined)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    
    logger.info(f"\n{'='*60}")
    logger.info("XGBoost Results:")
    logger.info(f"{'='*60}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    logger.info(f"{'='*60}\n")
    
    # Save model
    model_data = {
        'model': model,
        'tfidf': tfidf,
        'scaler': scaler,
        'metrics': {'precision': precision, 'recall': recall, 'f1': f1}
    }
    joblib.dump(model_data, model_path)
    logger.info(f"✅ Model saved to {model_path}")
    
    return model_data, precision, recall, f1


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train enhanced classical ML models')
    parser.add_argument('--data', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--val', type=str, required=True, help='Path to validation CSV')
    parser.add_argument('--outdir', type=str, default='app/models', help='Output directory')
    parser.add_argument('--models', type=str, nargs='+', default=['logistic', 'random_forest', 'xgboost'],
                       help='Models to train: logistic, random_forest, xgboost, lightgbm')
    
    args = parser.parse_args()
    
    # Create output directory
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_df, val_df = load_data(args.data, args.val)
    
    logger.info(f"\n{'='*60}")
    logger.info("Dataset Summary:")
    logger.info(f"{'='*60}")
    logger.info(f"Training samples:   {len(train_df):,}")
    logger.info(f"Validation samples: {len(val_df):,}")
    logger.info(f"{'='*60}\n")
    
    # Create enhanced features
    logger.info("Creating enhanced features from data...")
    with tqdm(total=2, desc="Feature extraction") as pbar:
        X_train_text, X_train_numeric, y_train = create_enhanced_features(train_df)
        pbar.update(1)
        X_val_text, X_val_numeric, y_val = create_enhanced_features(val_df)
        pbar.update(1)
    
    logger.info(f"Numeric features: {X_train_numeric.shape[1]} dimensions")
    
    # Train models
    results = {}
    
    if 'logistic' in args.models:
        results['logistic'] = train_logistic_regression(
            X_train_text, X_train_numeric, y_train,
            X_val_text, X_val_numeric, y_val,
            outdir / 'logistic_enhanced.pkl'
        )
    
    if 'random_forest' in args.models:
        results['random_forest'] = train_random_forest(
            X_train_text, X_train_numeric, y_train,
            X_val_text, X_val_numeric, y_val,
            outdir / 'random_forest_enhanced.pkl'
        )
    
    if 'xgboost' in args.models and XGBOOST_AVAILABLE:
        results['xgboost'] = train_xgboost(
            X_train_text, X_train_numeric, y_train,
            X_val_text, X_val_numeric, y_val,
            outdir / 'xgboost.pkl'
        )
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("Training Summary:")
    logger.info("="*60)
    for model_name, (_, precision, recall, f1) in results.items():
        logger.info(f"{model_name:20s} - F1: {f1:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}")
    logger.info("="*60)
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1][3])  # Sort by F1
    logger.info(f"\n🏆 Best Model: {best_model[0]} with F1-Score: {best_model[1][3]:.4f}")
    
    logger.info("\n✅ Training complete!")


if __name__ == '__main__':
    main()


