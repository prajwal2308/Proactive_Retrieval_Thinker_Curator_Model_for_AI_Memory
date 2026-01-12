"""Curator Agent - Practical relevance evaluator"""
import logging
from typing import Tuple, Dict
from pathlib import Path

from app.ml.classical.classical_inference import ClassicalInference
from app.config import CLASSICAL_MODELS

logger = logging.getLogger(__name__)


class CuratorAgent:
    """Curator Agent evaluates practical relevance using classical models
    
    The Curator focuses on 'what is useful to store or retrieve later' -
    using engineered features and heuristics for practical decision-making.
    """
    
    def __init__(self, model_name: str = 'random_forest'):
        """Initialize Curator with a classical model
        
        Args:
            model_name: Name of classical model ('logistic' or 'random_forest')
        """
        self.model_name = model_name
        self.model_path = CLASSICAL_MODELS.get(model_name)
        
        if not self.model_path:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Check if model exists
        if not Path(self.model_path).exists():
            logger.warning(f"Model not found at {self.model_path}. Using fallback.")
            self.model = None
        else:
            try:
                self.model = ClassicalInference(str(self.model_path))
                logger.info(f"Curator initialized with {model_name}")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                self.model = None
    
    def evaluate(
        self,
        text: str,
        position_normalized: float = 0.5,
        is_first: int = 0,
        is_last: int = 0,
        thread_length: int = 1,
        has_wiki_links: int = 0,
        num_wiki_links: int = 0
    ) -> Tuple[float, float, str]:
        """Evaluate practical relevance of text
        
        Args:
            text: Text segment to evaluate
            position_normalized: Normalized position in conversation [0, 1]
            is_first: Whether this is the first turn (0 or 1)
            is_last: Whether this is the last turn (0 or 1)
            thread_length: Total length of conversation thread
            has_wiki_links: Whether text contains wiki links (0 or 1)
            num_wiki_links: Number of wiki links in text
        
        Returns:
            Tuple of (score, confidence, explanation)
            - score: Float in [0, 1] representing practical relevance
            - confidence: Confidence in the prediction
            - explanation: Human-readable explanation with key features
        """
        if not self.model:
            # Fallback: use simple heuristics
            logger.warning("Model not available, using heuristic fallback")
            score = self._heuristic_score(
                text, position_normalized, has_wiki_links, num_wiki_links
            )
            return score, 0.6, f"Heuristic score based on text features"
        
        try:
            # NOTE: Removed has_wiki_links and num_wiki_links from model.predict()
            # These were causing data leakage (used to create labels)
            score, confidence, explanation = self.model.predict(
                text,
                position_normalized=position_normalized,
                is_first=is_first,
                is_last=is_last,
                thread_length=thread_length,
                # REMOVED: has_wiki_links, num_wiki_links (data leakage)
            )
            
            # NOTE: Models should score trivial text low naturally
            # If they don't, the models need retraining with better labels
            # (Trivial text penalty removed - models should learn this)
            
            logger.info(f"Curator evaluation: score={score:.3f}, confidence={confidence:.3f}")
            return score, confidence, explanation
            
        except Exception as e:
            logger.error(f"Curator evaluation failed: {e}")
            score = self._heuristic_score(
                text, position_normalized, has_wiki_links, num_wiki_links
            )
            return score, 0.5, f"Fallback heuristic used"
    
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
    
    def _heuristic_score(
        self,
        text: str,
        position_normalized: float = 0.5,
        has_wiki_links: int = 0,
        num_wiki_links: int = 0
    ) -> float:
        """Simple heuristic scoring when model is unavailable"""
        if not text or len(text.strip()) == 0:
            return 0.2
        
        score = 0.4  # Base score
        
        # Text length bonus (longer texts often more informative)
        text_len = len(text)
        word_count = len(text.split())
        if text_len > 200 or word_count > 30:
            score += 0.2
        elif text_len > 100 or word_count > 15:
            score += 0.15
        elif text_len > 50 or word_count > 8:
            score += 0.1
        elif text_len < 20 or word_count < 3:
            score -= 0.15
        
        # Wiki links bonus (external references indicate importance)
        if has_wiki_links:
            score += 0.2
        score += min(num_wiki_links * 0.05, 0.15)
        
        # Position bonus (middle of conversation often more important)
        if 0.3 <= position_normalized <= 0.7:
            score += 0.1
        
        # Content quality indicators
        text_lower = text.lower()
        
        # Numbers and statistics (practical information)
        if any(char.isdigit() for char in text):
            score += 0.05
        
        # Action verbs (practical instructions)
        action_verbs = ['use', 'apply', 'implement', 'create', 'build', 'develop', 
                       'execute', 'perform', 'run', 'start', 'stop', 'configure']
        if any(verb in text_lower for verb in action_verbs):
            score += 0.1
        
        # Personal information indicators (names, facts about user - highly practical)
        personal_indicators = ['name is', 'my name', 'i am', 'i\'m', 'call me', 'my', 'i like', 'i prefer', 'i work', 'i study']
        if any(indicator in text_lower for indicator in personal_indicators):
            score += 0.3  # Strong boost for personal information (very practical to remember)
        
        # Practical terms
        practical_terms = ['example', 'instance', 'case', 'scenario', 'step', 
                          'procedure', 'method', 'way', 'approach', 'solution']
        if any(term in text_lower for term in practical_terms):
            score += 0.1
        
        return min(max(score, 0.0), 1.0)
    
    def get_feature_attributions(self, text: str, **kwargs) -> Dict[str, float]:
        """Get feature attributions for explainability
        
        Returns:
            Dictionary of feature names to importance scores
        """
        if not self.model:
            return {}
        
        try:
            return self.model.get_feature_attributions(text, **kwargs)
        except Exception as e:
            logger.error(f"Failed to get feature attributions: {e}")
            return {}
