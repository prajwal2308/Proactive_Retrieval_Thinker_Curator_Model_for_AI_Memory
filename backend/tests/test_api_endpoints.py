"""Tests for API endpoints"""
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/api/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "version" in data


def test_health_endpoint():
    """Test health check endpoint"""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"


def test_agents_status():
    """Test agents status endpoint"""
    response = client.get("/api/agents/status")
    assert response.status_code == 200
    data = response.json()
    assert "thinker" in data
    assert "curator" in data
    assert "negotiator" in data


def test_negotiate_endpoint():
    """Test negotiate endpoint"""
    response = client.post("/api/agents/negotiate", json={
        "text": "Machine learning is transforming healthcare.",
        "strategy": "weighted"
    })
    
    assert response.status_code == 200
    data = response.json()
    
    # Check required fields
    assert "thinker_score" in data
    assert "curator_score" in data
    assert "final_score" in data
    assert "decision" in data
    assert "rationale" in data
    assert "strategy_used" in data
    
    # Check value ranges
    assert 0 <= data["thinker_score"] <= 1
    assert 0 <= data["curator_score"] <= 1
    assert 0 <= data["final_score"] <= 1
    assert data["decision"] in ["store", "summarize", "discard"]


def test_thinker_endpoint():
    """Test thinker endpoint"""
    response = client.post("/api/agents/thinker", json={
        "text": "This is a test text for semantic analysis."
    })
    
    assert response.status_code == 200
    data = response.json()
    
    assert "thinker_score" in data
    assert "confidence" in data
    assert "explain" in data
    assert 0 <= data["thinker_score"] <= 1


def test_curator_endpoint():
    """Test curator endpoint"""
    response = client.post("/api/agents/curator", json={
        "text": "This is a test text for practical analysis."
    })
    
    assert response.status_code == 200
    data = response.json()
    
    assert "curator_score" in data
    assert "confidence" in data
    assert "explain" in data
    assert 0 <= data["curator_score"] <= 1


def test_negotiate_with_custom_weights():
    """Test negotiation with custom weights"""
    response = client.post("/api/agents/negotiate", json={
        "text": "Test text",
        "strategy": "weighted",
        "weights": {
            "thinker": 0.8,
            "curator": 0.2
        }
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["strategy_used"] == "weighted"


def test_negotiate_confidence_strategy():
    """Test negotiation with confidence strategy"""
    response = client.post("/api/agents/negotiate", json={
        "text": "Test text",
        "strategy": "confidence"
    })
    
    assert response.status_code == 200
    data = response.json()
    assert data["strategy_used"] == "confidence"
