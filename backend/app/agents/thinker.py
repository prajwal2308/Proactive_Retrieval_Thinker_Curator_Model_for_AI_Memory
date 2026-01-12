"""Thinker Agent - Semantic importance evaluator"""
import logging
from typing import Tuple
from pathlib import Path

from app.ml.transformers.transformer_inference import TransformerInference
from app.config import TRANSFORMER_MODELS

logger = logging.getLogger(__name__)


class ThinkerAgent:
    """Thinker Agent evaluates semantic importance using transformer models
    
    The Thinker focuses on 'what matters conceptually' - understanding the
    semantic content and its potential importance for future context.
    """
    
    def __init__(self, model_name: str = 'deberta'):
        """Initialize Thinker with a transformer model
        
        Args:
            model_name: Name of transformer model ('deberta' or 'roberta')
        """
        self.model_name = model_name
        self.model_path = TRANSFORMER_MODELS.get(model_name)
        
        if not self.model_path:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Check for lightweight model first
        lightweight_path = Path(str(self.model_path) + '_lightweight.pkl')
        if lightweight_path.exists():
            logger.info(f"Using lightweight Thinker model")
            try:
                # Import the lightweight model class
                from app.ml.lightweight_thinker import LightweightThinker
                self.model = LightweightThinker()
                self.is_lightweight = True
                logger.info(f"Thinker initialized with lightweight model")
                return
            except Exception as e:
                logger.error(f"Failed to load lightweight model: {e}")
        
        # Check if full transformer model exists
        if not Path(self.model_path).exists():
            logger.warning(f"Model not found at {self.model_path}. Using fallback.")
            self.model = None
            self.is_lightweight = False
        else:
            try:
                self.model = TransformerInference(str(self.model_path))
                self.is_lightweight = False
                logger.info(f"Thinker initialized with {model_name}")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                self.model = None
                self.is_lightweight = False
    
    def evaluate(self, text: str) -> Tuple[float, float, str]:
        """Evaluate semantic importance of text
        
        Args:
            text: Text segment to evaluate
        
        Returns:
            Tuple of (score, confidence, explanation)
            - score: Float in [0, 1] representing semantic importance
            - confidence: Confidence in the prediction
            - explanation: Human-readable explanation with key semantic elements
        """
        if not self.model:
            # Fallback: use heuristic based on text features
            logger.warning("Model not available, using heuristic fallback")
            score = self._heuristic_score(text)
            return score, 0.5, f"Heuristic score based on text features (model not loaded)"
        
        # Check if using lightweight model
        if hasattr(self, 'is_lightweight') and self.is_lightweight:
            # Lightweight model has its own evaluate method
            return self.model.evaluate(text)
        
        try:
            score, confidence, explanation = self.model.predict(
                text,
                return_probabilities=True,
                return_attention=True
            )
            
            # NOTE: Models should score trivial text low naturally
            # If they don't, the models need retraining with better labels
            # (Trivial text penalty removed - models should learn this)
            
            logger.info(f"Thinker evaluation: score={score:.3f}, confidence={confidence:.3f}")
            return score, confidence, explanation
            
        except Exception as e:
            logger.error(f"Thinker evaluation failed: {e}")
            score = self._heuristic_score(text)
            return score, 0.5, f"Fallback heuristic used: {str(e)}"
    
    def _apply_trivial_penalty(self, text: str, score: float) -> float:
        """Apply penalty for trivial text to reduce scores for noise
        
        Args:
            text: Input text
            score: Original model score
            
        Returns:
            Adjusted score (lower for trivial text)
        """
        if not text or len(text.strip()) == 0:
            return 0.1  # Empty text should be very low
        
        text_lower = text.strip().lower()
        word_count = len(text.split())
        
        # Trivial patterns that should get very low scores
        trivial_patterns = [
            # Single word greetings
            r'^(hi|hello|hey|ok|okay|yes|no|thanks|thank you|bye|goodbye)$',
            # Two word greetings
            r'^(hi there|hello there|hey there|how are you|what\'?s up|sup)$',
            # Acknowledgments
            r'^(ok|okay|sure|yep|nope|alright|alrighty)$',
            # Very short responses
            r'^(lol|haha|hehe|wow|nice|cool|great|awesome)$',
        ]
        
        import re
        for pattern in trivial_patterns:
            if re.match(pattern, text_lower):
                # Trivial text: cap at 0.15
                return min(score, 0.15)
        
        # Very short text (1-2 words) without meaningful content
        if word_count <= 2 and len(text) < 15:
            # Check if it's just a greeting or acknowledgment
            if any(word in text_lower for word in ['hi', 'hello', 'hey', 'ok', 'okay', 'yes', 'no', 'thanks', 'bye']):
                return min(score, 0.15)
            # Otherwise, reduce by 50%
            return score * 0.5
        
        # Short text (3-5 words) with minimal content
        if word_count <= 5 and len(text) < 30:
            # Reduce score by 30% for very short text
            return score * 0.7
        
        return score
    
    def _heuristic_score(self, text: str) -> float:
        """Heuristic scoring for semantic importance when model unavailable"""
        if not text or len(text.strip()) == 0:
            return 0.3
        
        text_lower = text.lower()
        score = 0.4  # Base score
        
        # Length-based scoring
        word_count = len(text.split())
        if word_count > 20:
            score += 0.15
        elif word_count > 10:
            score += 0.1
        elif word_count < 3:
            score -= 0.1
        
        # Personal information indicators (names, facts about user)
        personal_indicators = ['name is', 'my name', 'i am', 'i\'m', 'call me', 'my', 'i like', 'i prefer', 'i work', 'i study']
        if any(indicator in text_lower for indicator in personal_indicators):
            score += 0.25  # Significant boost for personal information
        
        # Semantic indicators (technical terms, concepts, definitions)
        technical_indicators = [
            'machine learning', 'neural network', 'algorithm', 'model', 'data',
            'system', 'process', 'method', 'approach', 'technique', 'analysis',
            'research', 'study', 'experiment', 'theory', 'concept', 'principle',
            'framework', 'architecture', 'design', 'implementation', 'solution'
        ]
        
        for indicator in technical_indicators:
            if indicator in text_lower:
                score += 0.05
                break
        
        # Question indicators (questions often important)
        if '?' in text or any(q in text_lower for q in ['what', 'why', 'how', 'when', 'where', 'who']):
            score += 0.1
        
        # Definition patterns
        definition_patterns = ['is a', 'is an', 'is the', 'means', 'refers to', 'defined as']
        if any(pattern in text_lower for pattern in definition_patterns):
            score += 0.1
        
        # Scientific/technical content
        scientific_terms = ['hypothesis', 'experiment', 'result', 'conclusion', 'evidence', 
                           'scattering', 'wavelength', 'frequency', 'energy', 'force']
        if any(term in text_lower for term in scientific_terms):
            score += 0.15
        
        return min(max(score, 0.0), 1.0)
    
    def batch_evaluate(self, texts: list) -> list:
        """Evaluate multiple texts
        
        Args:
            texts: List of text segments
        
        Returns:
            List of (score, confidence) tuples
        """
        if not self.model:
            logger.warning("Model not available")
            return [(0.5, 0.5) for _ in texts]
        
        try:
            return self.model.batch_predict(texts)
        except Exception as e:
            logger.error(f"Batch evaluation failed: {e}")
            return [(0.5, 0.5) for _ in texts]
