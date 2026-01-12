"""Transformer model inference module"""
import torch
import numpy as np
import logging
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Tuple, List, Optional

logger = logging.getLogger(__name__)


class TransformerInference:
    """Transformer model inference wrapper"""
    
    def __init__(self, model_path: str):
        """Load model from path"""
        self.model_path = Path(model_path)
        self.model = None
        self.tokenizer = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.load_model()
    
    def load_model(self):
        """Load model and tokenizer"""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        logger.info(f"Loading model from {self.model_path}")
        logger.info(f"Using device: {self.device}")
        
        try:
            # Try loading tokenizer with fast tokenizer first, fallback to slow if needed
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            except Exception as tokenizer_error:
                logger.warning(f"Fast tokenizer failed, trying slow tokenizer: {tokenizer_error}")
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), use_fast=False)
            
            self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_path))
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def predict(
        self,
        text: str,
        return_probabilities: bool = True,
        return_attention: bool = False
    ) -> Tuple[float, float, str]:
        """Predict salience score
        
        Returns:
            (score, confidence, explanation)
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors='pt'
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=return_attention)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
        
        # Score is probability of salient class (class 1)
        score = float(probabilities[0][1].cpu())
        confidence = float(torch.max(probabilities[0]).cpu())
        
        # Generate explanation
        explanation = self._generate_explanation(
            text,
            score,
            outputs.attentions if return_attention else None,
            inputs
        )
        
        return score, confidence, explanation
    
    def _generate_explanation(
        self,
        text: str,
        score: float,
        attentions: Optional[tuple] = None,
        inputs: Optional[dict] = None
    ) -> str:
        """Generate explanation based on attention weights"""
        explanation = f"Semantic salience score: {score:.3f}. "
        
        if attentions and inputs:
            # Get last layer attention
            last_attention = attentions[-1][0].mean(dim=0)  # Average over heads
            
            # Get CLS token attention to other tokens
            cls_attention = last_attention[0, 1:].cpu().numpy()  # Skip CLS itself
            
            # Get top attended tokens
            tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            tokens = tokens[1:]  # Skip CLS
            
            # Remove special tokens and get top-k
            valid_indices = [
                i for i, token in enumerate(tokens)
                if token not in self.tokenizer.all_special_tokens
            ]
            
            if valid_indices:
                valid_attention = cls_attention[valid_indices]
                valid_tokens = [tokens[i] for i in valid_indices]
                
                top_k = min(3, len(valid_tokens))
                top_indices = np.argsort(valid_attention)[-top_k:][::-1]
                top_tokens = [valid_tokens[i] for i in top_indices]
                
                # Clean tokens (remove ## for subwords)
                top_tokens = [t.replace('##', '') for t in top_tokens]
                
                explanation += f"Key semantic elements: {', '.join(top_tokens)}"
            else:
                explanation += "Based on contextual understanding"
        else:
            explanation += "Based on semantic analysis"
        
        return explanation
    
    def batch_predict(self, texts: List[str], batch_size: int = 32) -> List[Tuple[float, float]]:
        """Batch prediction for multiple texts
        
        Returns:
            List of (score, confidence) tuples
        """
        results = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            
            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors='pt'
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)
            
            # Extract scores
            for probs in probabilities:
                score = float(probs[1].cpu())
                confidence = float(torch.max(probs).cpu())
                results.append((score, confidence))
        
        return results
