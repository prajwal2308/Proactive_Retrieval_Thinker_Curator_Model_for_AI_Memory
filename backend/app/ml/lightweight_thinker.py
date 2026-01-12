#!/usr/bin/env python3
"""Lightweight rule-based Thinker model for immediate functionality"""
import re
import numpy as np
from typing import Tuple


class LightweightThinker:
    """Rule-based semantic importance evaluator
    
    This provides dynamic predictions based on text features while
    the full transformer model trains.
    """
    
    def __init__(self):
        # Keywords that indicate semantic importance
        self.important_keywords = {
            'because', 'therefore', 'thus', 'consequently', 'hence',
            'explain', 'reason', 'cause', 'effect', 'result',
            'definition', 'means', 'refers', 'indicates', 'represents',
            'theory', 'principle', 'concept', 'idea', 'hypothesis',
            'research', 'study', 'evidence', 'data', 'analysis',
            'important', 'significant', 'crucial', 'essential', 'key',
            'fundamental', 'primary', 'main', 'core', 'central'
        }
        
        # Question words indicate information-seeking
        self.question_words = {'what', 'why', 'how', 'when', 'where', 'who', 'which'}
        
    def evaluate(self, text: str) -> Tuple[float, float, str]:
        """Evaluate semantic importance of text
        
        Args:
            text: Text segment to evaluate
        
        Returns:
            Tuple of (score, confidence, explanation)
        """
        if not text or len(text.strip()) == 0:
            return 0.3, 0.5, "Empty or very short text"
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        score = 0.5  # Base score
        features = []
        
        # Feature 1: Text length (longer = more content)
        if len(text) > 200:
            score += 0.15
            features.append("substantial length")
        elif len(text) > 100:
            score += 0.08
            features.append("moderate length")
        
        # Feature 2: Important keywords
        keyword_count = sum(1 for word in words if word in self.important_keywords)
        if keyword_count > 0:
            score += min(keyword_count * 0.05, 0.2)
            features.append(f"{keyword_count} semantic keywords")
        
        # Feature 3: Questions (information-seeking)
        if any(word in words for word in self.question_words):
            score += 0.1
            features.append("question/inquiry")
        
        # Feature 4: Sentence complexity (multiple sentences = more content)
        sentence_count = len(re.findall(r'[.!?]+', text))
        if sentence_count > 2:
            score += 0.1
            features.append(f"{sentence_count} sentences")
        
        # Feature 5: Technical/scientific terms (capitalized words, numbers)
        caps_count = len(re.findall(r'\b[A-Z][a-z]+\b', text))
        if caps_count > 2:
            score += 0.08
            features.append("technical terms")
        
        # Feature 6: Numbers/data (indicates factual content)
        if re.search(r'\d+', text):
            score += 0.07
            features.append("contains data/numbers")
        
        # Normalize score to [0, 1]
        score = min(max(score, 0.0), 1.0)
        
        # Confidence based on number of features detected
        confidence = min(0.5 + len(features) * 0.08, 0.9)
        
        # Generate explanation
        if features:
            explanation = f"Semantic analysis: {', '.join(features)}"
        else:
            explanation = "Basic text with limited semantic markers"
        
        return score, confidence, explanation


def create_lightweight_model(output_path: str):
    """Create and save lightweight model"""
    import joblib
    
    model = LightweightThinker()
    
    # Save as a simple object
    model_data = {
        'model': model,
        'type': 'lightweight_thinker',
        'version': '1.0'
    }
    
    joblib.dump(model_data, output_path)
    print(f"Lightweight Thinker model saved to {output_path}")
    
    # Test it
    test_texts = [
        "Hello",
        "The sky is blue because of Rayleigh scattering.",
        "Machine learning uses neural networks for pattern recognition in complex datasets."
    ]
    
    print("\nTest predictions:")
    for text in test_texts:
        score, conf, expl = model.evaluate(text)
        print(f"\nText: {text[:50]}...")
        print(f"Score: {score:.3f}, Confidence: {conf:.3f}")
        print(f"Explanation: {expl}")


if __name__ == '__main__':
    import sys
    output_path = sys.argv[1] if len(sys.argv) > 1 else 'app/models/lightweight_thinker.pkl'
    create_lightweight_model(output_path)
