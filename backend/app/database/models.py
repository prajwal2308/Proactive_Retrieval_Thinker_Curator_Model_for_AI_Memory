"""Pydantic models for API requests and responses"""
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum


class DecisionType(str, Enum):
    """Memory decision types"""
    STORE = "store"
    SUMMARIZE = "summarize"
    DISCARD = "discard"


class NegotiationStrategy(str, Enum):
    """Negotiation strategies"""
    WEIGHTED = "weighted"
    CONFIDENCE = "confidence"
    LLM_DEBATE = "llm_debate"


# Request Models
class SalienceRequest(BaseModel):
    """Request for salience prediction"""
    conversation_id: str
    turn_id: int
    text: str
    model: Optional[str] = "deberta"  # deberta, roberta, logistic, random_forest


class ThinkerRequest(BaseModel):
    """Request for thinker agent"""
    text: str


class CuratorRequest(BaseModel):
    """Request for curator agent"""
    text: str


class NegotiationRequest(BaseModel):
    """Request for agent negotiation"""
    text: str
    strategy: NegotiationStrategy = NegotiationStrategy.WEIGHTED
    weights: Optional[Dict[str, float]] = None  # {"thinker": 0.7, "curator": 0.3}


class MemoryStoreRequest(BaseModel):
    """Request to store memory"""
    conversation_id: str
    turn_id: int
    text: str
    metadata: Optional[Dict[str, Any]] = None


# Response Models
class SalienceResponse(BaseModel):
    """Response for salience prediction"""
    salience_score: float
    model: str
    confidence: Optional[float] = None


class ThinkerResponse(BaseModel):
    """Response from thinker agent"""
    thinker_score: float
    confidence: float
    explain: str


class CuratorResponse(BaseModel):
    """Response from curator agent"""
    curator_score: float
    confidence: float
    explain: str


class NegotiationResponse(BaseModel):
    """Response from negotiation"""
    thinker_score: float
    curator_score: float
    final_score: float
    decision: DecisionType
    rationale: str
    strategy_used: str
    llm_response: Optional[str] = None  # AI-generated response


class MemoryStoreResponse(BaseModel):
    """Response from memory storage"""
    status: str  # "ok", "discarded", "duplicate", "updated", "summarized"
    memory_id: str
    is_duplicate: bool = False
    message: Optional[str] = None
    consolidation_info: Optional[Dict[str, Any]] = None  # Info about consolidation/update
    contradictions_removed: Optional[int] = None  # Number of contradictory memories removed


class MemoryDocument(BaseModel):
    """Memory document stored in MongoDB"""
    model_config = ConfigDict(extra="ignore")
    
    memory_id: str = Field(default_factory=lambda: "")
    conversation_id: str
    turn_id: int
    text: str
    thinker_score: float
    curator_score: float
    final_score: float
    decision: DecisionType
    rationale: str
    metadata: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MemoryListResponse(BaseModel):
    """Response for memory list"""
    memories: List[MemoryDocument]
    total: int
    page: int
    page_size: int
