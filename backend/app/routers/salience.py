"""Salience prediction endpoints"""
from fastapi import APIRouter, HTTPException
import logging

from app.database.models import SalienceRequest, SalienceResponse
from app.ml.transformers.transformer_inference import TransformerInference
from app.ml.classical.classical_inference import ClassicalInference
from app.config import TRANSFORMER_MODELS, CLASSICAL_MODELS
from pathlib import Path

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/salience", tags=["salience"])

# Model cache
_model_cache = {}


def get_model(model_name: str):
    """Get or load model from cache"""
    if model_name in _model_cache:
        return _model_cache[model_name]
    
    # Try to load model
    try:
        if model_name in ['deberta', 'roberta']:
            model_path = TRANSFORMER_MODELS[model_name]
            if Path(model_path).exists():
                model = TransformerInference(str(model_path))
                _model_cache[model_name] = model
                return model
        elif model_name in ['logistic', 'random_forest']:
            model_path = CLASSICAL_MODELS[model_name]
            if Path(model_path).exists():
                model = ClassicalInference(str(model_path))
                _model_cache[model_name] = model
                return model
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {e}")
    
    return None


@router.post("/predict", response_model=SalienceResponse)
async def predict_salience(request: SalienceRequest):
    """Predict salience score for a text segment
    
    Args:
        request: SalienceRequest with conversation_id, turn_id, text, and optional model
    
    Returns:
        SalienceResponse with salience_score and model used
    """
    try:
        model_name = request.model or 'deberta'
        model = get_model(model_name)
        
        if not model:
            raise HTTPException(
                status_code=503,
                detail=f"Model '{model_name}' not available. Please train the model first."
            )
        
        # Get prediction
        score, confidence, _ = model.predict(request.text)
        
        logger.info(
            f"Salience prediction for conversation {request.conversation_id}, "
            f"turn {request.turn_id}: score={score:.3f}"
        )
        
        return SalienceResponse(
            salience_score=score,
            model=model_name,
            confidence=confidence
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Salience prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
