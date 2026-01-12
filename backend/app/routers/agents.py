"""Agent endpoints for Thinker, Curator, and Negotiation"""
from fastapi import APIRouter, HTTPException
import logging

from app.database.models import (
    ThinkerRequest, ThinkerResponse,
    CuratorRequest, CuratorResponse,
    NegotiationRequest, NegotiationResponse,
    NegotiationStrategy
)
from app.agents.thinker import ThinkerAgent
from app.agents.curator import CuratorAgent
from app.agents.negotiation import Negotiator
from app.config import THINKER_WEIGHT, CURATOR_WEIGHT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agents", tags=["agents"])

# Initialize agents (lazy loading)
_thinker = None
_curator = None
_negotiator = None


def reset_agents():
    """Reset all cached agents - useful after model updates"""
    global _thinker, _curator, _negotiator
    _thinker = None
    _curator = None
    _negotiator = None
    logger.info("All agents reset")


def get_thinker():
    """Get or initialize Thinker agent"""
    global _thinker
    if _thinker is None:
        try:
            _thinker = ThinkerAgent(model_name='deberta')
        except Exception as e:
            logger.warning(f"Failed to initialize Thinker with deberta, trying roberta: {e}")
            try:
                _thinker = ThinkerAgent(model_name='roberta')
            except Exception as e2:
                logger.error(f"Failed to initialize Thinker: {e2}")
                _thinker = ThinkerAgent(model_name='deberta')  # Will use fallback
    return _thinker


def get_curator():
    """Get or initialize Curator agent"""
    global _curator
    if _curator is None:
        try:
            _curator = CuratorAgent(model_name='random_forest')
        except Exception as e:
            logger.warning(f"Failed to initialize Curator with random_forest, trying logistic: {e}")
            try:
                _curator = CuratorAgent(model_name='logistic')
            except Exception as e2:
                logger.error(f"Failed to initialize Curator: {e2}")
                _curator = CuratorAgent(model_name='random_forest')  # Will use fallback
    return _curator


def get_negotiator():
    """Get or initialize Negotiator"""
    global _negotiator
    if _negotiator is None:
        _negotiator = Negotiator()
    return _negotiator


@router.post("/thinker", response_model=ThinkerResponse)
async def thinker_evaluate(request: ThinkerRequest):
    """Evaluate text using Thinker agent (semantic importance)
    
    Args:
        request: ThinkerRequest with text
    
    Returns:
        ThinkerResponse with score, confidence, and explanation
    """
    try:
        thinker = get_thinker()
        score, confidence, explanation = thinker.evaluate(request.text)
        
        logger.info(f"Thinker evaluated text: score={score:.3f}")
        
        return ThinkerResponse(
            thinker_score=score,
            confidence=confidence,
            explain=explanation
        )
        
    except Exception as e:
        logger.error(f"Thinker evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/curator", response_model=CuratorResponse)
async def curator_evaluate(request: CuratorRequest):
    """Evaluate text using Curator agent (practical relevance)
    
    Args:
        request: CuratorRequest with text
    
    Returns:
        CuratorResponse with score, confidence, and explanation
    """
    try:
        curator = get_curator()
        score, confidence, explanation = curator.evaluate(request.text)
        
        logger.info(f"Curator evaluated text: score={score:.3f}")
        
        return CuratorResponse(
            curator_score=score,
            confidence=confidence,
            explain=explanation
        )
        
    except Exception as e:
        logger.error(f"Curator evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/negotiate", response_model=NegotiationResponse)
async def negotiate(request: NegotiationRequest):
    """Negotiate between Thinker and Curator for final decision
    
    Args:
        request: NegotiationRequest with text, strategy, and optional weights
    
    Returns:
        NegotiationResponse with both scores, final score, decision, and rationale
    """
    try:
        # Get evaluations from both agents
        thinker = get_thinker()
        curator = get_curator()
        
        thinker_score, thinker_conf, thinker_explain = thinker.evaluate(request.text)
        curator_score, curator_conf, curator_explain = curator.evaluate(request.text)
        
        # Negotiate
        negotiator = get_negotiator()
        final_score, decision, rationale = negotiator.negotiate(
            thinker_score=thinker_score,
            thinker_confidence=thinker_conf,
            thinker_explain=thinker_explain,
            curator_score=curator_score,
            curator_confidence=curator_conf,
            curator_explain=curator_explain,
            strategy=request.strategy,
            weights=request.weights
        )
        
        # Generate LLM response
        try:
            from app.services.llm_service import get_llm_service
            llm_service = get_llm_service()
            
            salience_context = {
                'thinker_score': thinker_score,
                'curator_score': curator_score,
                'final_score': final_score,
                'decision': decision.value,
                'rationale': rationale
            }
            
            llm_response = llm_service.generate_response(request.text, salience_context)
        except Exception as e:
            logger.warning(f"LLM generation failed, using fallback: {e}")
            llm_response = None
        
        logger.info(
            f"Negotiation complete: Thinker={thinker_score:.2f}, "
            f"Curator={curator_score:.2f}, Final={final_score:.2f}, "
            f"Decision={decision.value}"
        )
        
        return NegotiationResponse(
            thinker_score=thinker_score,
            curator_score=curator_score,
            final_score=final_score,
            decision=decision,
            rationale=rationale,
            strategy_used=request.strategy.value,
            llm_response=llm_response
        )
        
    except Exception as e:
        logger.error(f"Negotiation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status")
async def agents_status():
    """Get status of all agents"""
    try:
        thinker = get_thinker()
        curator = get_curator()
        negotiator = get_negotiator()
        
        return {
            "thinker": {
                "available": thinker.model is not None,
                "model": thinker.model_name if thinker else None
            },
            "curator": {
                "available": curator.model is not None,
                "model": curator.model_name if curator else None
            },
            "negotiator": {
                "available": True,
                "llm_debate_available": negotiator.llm_available if negotiator else False
            }
        }
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
