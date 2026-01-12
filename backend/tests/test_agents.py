"""Tests for agent modules"""
import pytest
from app.agents.negotiation import Negotiator
from app.database.models import DecisionType, NegotiationStrategy


def test_weighted_average_negotiation():
    """Test weighted average negotiation strategy"""
    negotiator = Negotiator()
    
    final_score, decision, rationale = negotiator.negotiate(
        thinker_score=0.8,
        thinker_confidence=0.9,
        thinker_explain="High semantic importance",
        curator_score=0.6,
        curator_confidence=0.8,
        curator_explain="Moderate practical relevance",
        strategy=NegotiationStrategy.WEIGHTED,
        weights={'thinker': 0.7, 'curator': 0.3}
    )
    
    # Expected: 0.7 * 0.8 + 0.3 * 0.6 = 0.74
    assert abs(final_score - 0.74) < 0.01
    assert decision == DecisionType.STORE  # Should be > 0.7 threshold
    assert "weighted" in rationale.lower()


def test_confidence_arbitration():
    """Test confidence-based arbitration strategy"""
    negotiator = Negotiator()
    
    # Case where thinker has much higher confidence
    final_score, decision, rationale = negotiator.negotiate(
        thinker_score=0.9,
        thinker_confidence=0.95,
        thinker_explain="Very confident",
        curator_score=0.4,
        curator_confidence=0.6,
        curator_explain="Less confident",
        strategy=NegotiationStrategy.CONFIDENCE
    )
    
    # Should defer to thinker due to high confidence
    assert final_score == 0.9
    assert decision == DecisionType.STORE


def test_score_to_decision():
    """Test score to decision mapping"""
    negotiator = Negotiator()
    
    # Test store threshold
    assert negotiator._score_to_decision(0.8) == DecisionType.STORE
    
    # Test summarize range
    assert negotiator._score_to_decision(0.5) == DecisionType.SUMMARIZE
    
    # Test discard threshold
    assert negotiator._score_to_decision(0.3) == DecisionType.DISCARD
