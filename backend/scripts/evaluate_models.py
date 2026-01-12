#!/usr/bin/env python3
"""
Cleaned Evaluation Script for Thinker-Curator System
Evaluates model performance on the validation dataset.
"""
import pandas as pd
import numpy as np
import joblib
import logging
import os
import sys
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Constants
DATA_DIR = Path("backend/app/ml/data")
MODEL_DIR = Path("backend/app/models")
VAL_FILE = DATA_DIR / "dev.csv"

def load_data(path: Path) -> pd.DataFrame:
    """Load validation data"""
    if not path.exists():
        logger.error(f"❌ Data file not found: {path}")
        sys.exit(1)
    
    logger.info(f"Loading data from {path}...")
    return pd.read_csv(path)

def create_features(df: pd.DataFrame):
    """
    Create features matching the training logic.
    Note: This must match the logic used during training!
    """
    # Text features
    text_features = df['segment_text'].fillna('')
    
    # Numeric features (simplified version to match common training patterns)
    # We need to be careful here to match exactly what the model expects.
    # Since we don't know exactly which feature set the user's pre-trained model uses,
    # we'll try to reconstruct the standard feature set used in `train_classical.py`.
    
    text_length = df['text_length'].fillna(0).values
    word_count = text_features.str.split().str.len().fillna(0).values
    avg_word_length = np.where(word_count > 0, text_length / (word_count + 1e-8), 0)
    
    numeric_features = np.column_stack([
        df['position_normalized'].fillna(0.5).values,
        df['is_first'].fillna(0).values,
        df['is_last'].fillna(0).values,
        df['thread_length'].fillna(1).values,
        text_length,
        word_count,
        avg_word_length,
        # np.log1p(text_length), # Removed to match model expectation (1007 features)
    ])
    
    # Labels (Ground Truth)
    # Use the same logic as training to define "True" labels for evaluation
    # Default: score > median or has_wiki_links
    median_score = df['score'].median()
    labels = ((df['score'].fillna(0) > median_score) | (df['has_wiki_links'] == 1)).astype(int).values
    
    return text_features, numeric_features, labels

def evaluate_model(model_path: Path, X_text, X_numeric, y_true, model_name: str):
    """Evaluate a single model"""
    if not model_path.exists():
        logger.warning(f"⚠️  Model not found: {model_path}")
        return
    
    logger.info(f"\nEvaluating {model_name}...")
    try:
        model_data = joblib.load(model_path)
        model = model_data['model']
        tfidf = model_data['tfidf']
        
        # Transform text
        X_tfidf = tfidf.transform(X_text)
        
        # Combine features
        # Check if model expects scaled features
        if 'scaler' in model_data:
            scaler = model_data['scaler']
            X_numeric_transformed = scaler.transform(X_numeric)
        else:
            X_numeric_transformed = X_numeric
            
        X_combined = np.hstack([X_tfidf.toarray(), X_numeric_transformed])
        
        # DEBUG: Check features
        logger.info(f"  Feature shape: {X_combined.shape}")
        logger.info(f"  Feature mean: {X_combined.mean():.4f}, max: {X_combined.max():.4f}")
        
        # Predict
        y_pred = model.predict(X_combined)
        
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_combined)
            logger.info(f"  Probabilities (first 5): {y_prob[:5]}")
            logger.info(f"  Mean prob class 1: {y_prob[:, 1].mean():.4f}")
        
        # Metrics
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        logger.info(f"✅ {model_name} Results:")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1-Score:  {f1:.4f}")
        
        return {
            "model": model_name,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
        
    except Exception as e:
        logger.error(f"❌ Error evaluating {model_name}: {e}")
        return None

def main():
    logger.info("🚀 Starting Model Evaluation")
    
    # Load data
    df = load_data(VAL_FILE)
    logger.info(f"Loaded {len(df)} samples")
    
    # Prepare features
    X_text, X_numeric, y_true = create_features(df)
    
    # Evaluate Curator Models
    results = []
    
    # Logistic Regression
    res_lr = evaluate_model(MODEL_DIR / "logistic.pkl", X_text, X_numeric, y_true, "Logistic Regression")
    if res_lr: results.append(res_lr)
    
    # Random Forest
    res_rf = evaluate_model(MODEL_DIR / "random_forest.pkl", X_text, X_numeric, y_true, "Random Forest")
    if res_rf: results.append(res_rf)
    
    # XGBoost
    res_xgb = evaluate_model(MODEL_DIR / "xgboost.pkl", X_text, X_numeric, y_true, "XGBoost")
    if res_xgb: results.append(res_xgb)
    
    # Summary
    if results:
        logger.info("\n" + "="*50)
        logger.info("📊 FINAL SUMMARY")
        logger.info("="*50)
        print(f"{'Model':<20} | {'F1':<8} | {'Precision':<10} | {'Recall':<8}")
        print("-" * 55)
        for res in results:
            print(f"{res['model']:<20} | {res['f1']:.4f}   | {res['precision']:.4f}     | {res['recall']:.4f}")
        print("-" * 55)
    else:
        logger.warning("No models were successfully evaluated.")

if __name__ == "__main__":
    main()
