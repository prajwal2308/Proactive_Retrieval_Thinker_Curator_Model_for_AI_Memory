"""Classical model inference module"""
import joblib
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

logger = logging.getLogger(__name__)


class ClassicalInference:
    """Classical model inference wrapper"""
    
    def __init__(self, model_path: str):
        """Load model from path"""
        self.model_path = Path(model_path)
        self.model_data = None
        self.model = None
        self.tfidf = None
        self.load_model()
    
    def load_model(self):
        """Load model and components"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Loading model from {self.model_path}")
        self.model_data = joblib.load(self.model_path)
        self.model = self.model_data['model']
        self.tfidf = self.model_data['tfidf']
        logger.info("Model loaded successfully")
    
    def prepare_features(
        self,
        text: str,
        position_normalized: float = 0.5,
        is_first: int = 0,
        is_last: int = 0,
        thread_length: int = 1,
        text_length: Optional[int] = None,
        # REMOVED: has_wiki_links, num_wiki_links (data leakage - were used to create labels)
    ) -> np.ndarray:
        """Prepare features for inference"""
        # Text features
        text_features = self.tfidf.transform([text])
        
        # Numeric features
        if text_length is None:
            text_length = len(text)
        
        # NOTE: Removed data leakage features (has_wiki_links, num_wiki_links, score)
        # These were used to create labels during training, causing 100% accuracy
        numeric_features = np.array([[
            position_normalized,
            is_first,
            is_last,
            thread_length,
            text_length,
            # REMOVED: has_wiki_links, num_wiki_links (data leakage)
            # REMOVED: score features (data leakage)
        ]])
        
        # Combine
        combined_features = np.hstack([text_features.toarray(), numeric_features])
        return combined_features
    
    def predict(
        self,
        text: str,
        **kwargs
    ) -> Tuple[float, float, str]:
        """Predict salience score
        
        Returns:
            (score, confidence, explanation)
        """
        # Prepare features
        X = self.prepare_features(text, **kwargs)
        
        # Get prediction and probability
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Score is the probability of being salient (class 1)
        score = float(probabilities[1])
        confidence = float(max(probabilities))  # Confidence is max probability
        
        # Generate explanation based on feature importance (if available)
        explanation = self._generate_explanation(X, score)
        
        return score, confidence, explanation
    
    def _generate_explanation(self, X: np.ndarray, score: float) -> str:
        """Generate explanation for prediction"""
        # For logistic regression, we can use coefficients
        if hasattr(self.model, 'coef_'):
            # Get top feature contributions
            feature_contributions = X[0] * self.model.coef_[0]
            top_indices = np.argsort(np.abs(feature_contributions))[-3:][::-1]
            
            explanation = f"Salience score: {score:.3f}. "
            explanation += "Key factors: "
            
            # Get TF-IDF vocabulary
            vocab = {v: k for k, v in self.tfidf.vocabulary_.items()}
            num_tfidf_features = len(vocab)
            
            factors = []
            for idx in top_indices:
                if idx < num_tfidf_features:
                    word = vocab.get(idx, f"feature_{idx}")
                    factors.append(f"'{word}'")  
                else:
                    # Numeric features (removed leaky features)
                    feature_names = ['position', 'is_first', 'is_last', 'thread_length', 
                                   'text_length']  # Removed: has_wiki_links, num_wiki_links
                    feature_idx = idx - num_tfidf_features
                    if feature_idx < len(feature_names):
                        factors.append(feature_names[feature_idx])
            
            explanation += ", ".join(factors)
            return explanation
        else:
            # For Random Forest or other models
            return f"Salience score: {score:.3f} based on ensemble decision"
    
    def get_feature_attributions(self, text: str, **kwargs) -> Dict[str, float]:
        """Get feature attributions for explainability"""
        X = self.prepare_features(text, **kwargs)
        
        if hasattr(self.model, 'coef_'):
            # Logistic regression coefficients
            contributions = X[0] * self.model.coef_[0]
            return {f"feature_{i}": float(contrib) for i, contrib in enumerate(contributions)}
        elif hasattr(self.model, 'feature_importances_'):
            # Random forest feature importances
            return {f"feature_{i}": float(imp) for i, imp in enumerate(self.model.feature_importances_)}
        else:
            return {}
