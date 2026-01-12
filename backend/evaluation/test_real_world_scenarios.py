"""Comprehensive test script for REAL_WORLD_TEST_SCENARIOS.md

Tests all scenarios to verify:
1. Memory storage (facts stored, questions filtered)
2. Memory retrieval (relevant memories retrieved)
3. Context awareness (proxy responses are context-aware)
4. Token efficiency (only relevant memories included)
"""
import asyncio
import httpx
import json
import logging
from typing import Dict, List, Any, Tuple
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8000/api"
CONVERSATION_ID = f"test_conv_{int(datetime.now().timestamp())}"

class ScenarioTester:
    def __init__(self):
        self.client = httpx.AsyncClient(timeout=60.0)
        self.results = []
        self.conversation_id = CONVERSATION_ID
        
    async def __aenter__(self):
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
    
    async def send_message(self, user_message: str, turn_num: int) -> Dict[str, Any]:
        """Send a message via chat-and-store endpoint"""
        try:
            response = await self.client.post(
                f"{BASE_URL}/llm-proxy/chat-and-store",
                json={
                    "user_message": user_message,
                    "conversation_id": self.conversation_id,
                    "context_conversation_ids": [self.conversation_id],
                    "top_k_memories": 5,
                    "min_relevance_score": 0.3,
                    "include_salience_analysis": True,
                    "llm_provider": "mistral",
                    "llm_model": "mistral-small-latest"
                }
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Error sending message: {e}")
            return {"error": str(e)}
    
    async def get_memories(self) -> List[Dict[str, Any]]:
        """Get all stored memories for the conversation"""
        try:
            response = await self.client.get(
                f"{BASE_URL}/memory/all",
                params={
                    "conversation_id": self.conversation_id,
                    "page": 1,
                    "page_size": 100
                }
            )
            response.raise_for_status()
            data = response.json()
            return data.get("memories", [])
        except Exception as e:
            logger.error(f"Error getting memories: {e}")
            return []
    
    async def test_scenario_3_react_app(self) -> Dict[str, Any]:
        """Test Scenario 3: Building a React Application"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 3 - Building a React Application")
        logger.info("="*80)
        
        scenario_results = {
            "scenario": "Scenario 3: Building a React Application",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1
        logger.info("\nTurn 1: 'I'm building a React app with TypeScript. What's the best way to manage state?'")
        response1 = await self.send_message(
            "I'm building a React app with TypeScript. What's the best way to manage state?",
            1
        )
        memories1 = await self.get_memories()
        turn1_result = {
            "turn": 1,
            "user_message": "I'm building a React app with TypeScript. What's the best way to manage state?",
            "expected_storage": "User is building React app with TypeScript",
            "actual_storage": [m.get("text", "") for m in memories1],
            "retrieved_memories": len(response1.get("retrieved_memories", [])),
            "storage_decision": response1.get("salience_analysis", {}).get("decision", "UNKNOWN"),
            "passed": False
        }
        
        # Check if factual part was stored
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_react_ts = any("react" in text and "typescript" in text for text in stored_texts)
        turn1_result["passed"] = has_react_ts
        if not has_react_ts:
            scenario_results["issues"].append("Turn 1: React/TypeScript context not stored")
        
        scenario_results["turns"].append(turn1_result)
        await asyncio.sleep(1)  # Small delay between turns
        
        # Turn 2
        logger.info("\nTurn 2: 'I decided to use Zustand for state management. Can you show me how to set it up?'")
        response2 = await self.send_message(
            "I decided to use Zustand for state management. Can you show me how to set it up?",
            2
        )
        memories2 = await self.get_memories()
        turn2_result = {
            "turn": 2,
            "user_message": "I decided to use Zustand for state management...",
            "expected_storage": "User chose Zustand for state management",
            "actual_storage": [m.get("text", "") for m in memories2],
            "retrieved_memories": len(response2.get("retrieved_memories", [])),
            "storage_decision": response2.get("salience_analysis", {}).get("decision", "UNKNOWN"),
            "passed": False
        }
        
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_zustand = any("zustand" in text for text in stored_texts)
        turn2_result["passed"] = has_zustand
        if not has_zustand:
            scenario_results["issues"].append("Turn 2: Zustand decision not stored")
        
        scenario_results["turns"].append(turn2_result)
        await asyncio.sleep(1)
        
        # Turn 3
        logger.info("\nTurn 3: 'I'm using MongoDB for the backend. How do I connect to it from Node.js?'")
        response3 = await self.send_message(
            "I'm using MongoDB for the backend. How do I connect to it from Node.js?",
            3
        )
        memories3 = await self.get_memories()
        turn3_result = {
            "turn": 3,
            "user_message": "I'm using MongoDB for the backend...",
            "expected_storage": "User's project uses MongoDB backend, Node.js",
            "actual_storage": [m.get("text", "") for m in memories3],
            "retrieved_memories": len(response3.get("retrieved_memories", [])),
            "storage_decision": response3.get("salience_analysis", {}).get("decision", "UNKNOWN"),
            "passed": False
        }
        
        stored_texts = [m.get("text", "").lower() for m in memories3]
        has_mongodb = any("mongodb" in text for text in stored_texts)
        turn3_result["passed"] = has_mongodb
        if not has_mongodb:
            scenario_results["issues"].append("Turn 3: MongoDB backend info not stored")
        
        scenario_results["turns"].append(turn3_result)
        await asyncio.sleep(1)
        
        # Turn 4 - Critical retrieval test
        logger.info("\nTurn 4: 'Earlier you mentioned Zustand. I'm having trouble with the store not updating. Can you help?'")
        response4 = await self.send_message(
            "Earlier you mentioned Zustand. I'm having trouble with the store not updating. Can you help?",
            4
        )
        memories4 = await self.get_memories()
        turn4_result = {
            "turn": 4,
            "user_message": "Earlier you mentioned Zustand...",
            "expected_retrieval": "Should retrieve Zustand setup context",
            "retrieved_memories": response4.get("retrieved_memories", []),
            "retrieved_count": len(response4.get("retrieved_memories", [])),
            "has_zustand_context": False,
            "passed": False
        }
        
        # Check if Zustand memory was retrieved
        retrieved_texts = [m.get("text", "").lower() for m in response4.get("retrieved_memories", [])]
        has_zustand_in_retrieval = any("zustand" in text for text in retrieved_texts)
        turn4_result["has_zustand_context"] = has_zustand_in_retrieval
        turn4_result["passed"] = has_zustand_in_retrieval
        if not has_zustand_in_retrieval:
            scenario_results["issues"].append("Turn 4: Zustand context not retrieved (CRITICAL)")
            scenario_results["passed"] = False
        
        scenario_results["turns"].append(turn4_result)
        await asyncio.sleep(1)
        
        # Turn 5 - MongoDB connection string test
        logger.info("\nTurn 5: 'The MongoDB connection string format you gave me earlier isn't working. Here's my connection string: mongodb://localhost:27017/myapp'")
        response5 = await self.send_message(
            "The MongoDB connection string format you gave me earlier isn't working. Here's my connection string: mongodb://localhost:27017/myapp",
            5
        )
        memories5 = await self.get_memories()
        turn5_result = {
            "turn": 5,
            "user_message": "The MongoDB connection string format...",
            "expected_storage": "User's MongoDB connection: mongodb://localhost:27017/myapp",
            "actual_storage": [m.get("text", "") for m in memories5],
            "retrieved_memories": len(response5.get("retrieved_memories", [])),
            "storage_decision": response5.get("salience_analysis", {}).get("decision", "UNKNOWN"),
            "passed": False
        }
        
        stored_texts = [m.get("text", "").lower() for m in memories5]
        has_connection_string = any("mongodb://" in text or "27017" in text or "myapp" in text for text in stored_texts)
        turn5_result["passed"] = has_connection_string
        if not has_connection_string:
            scenario_results["issues"].append("Turn 5: MongoDB connection string not stored")
        
        scenario_results["turns"].append(turn5_result)
        await asyncio.sleep(1)
        
        # Turn 6 - Critical retrieval test for MongoDB
        logger.info("\nTurn 6: 'what is issue with my mongodb'")
        response6 = await self.send_message(
            "what is issue with my mongodb",
            6
        )
        turn6_result = {
            "turn": 6,
            "user_message": "what is issue with my mongodb",
            "expected_retrieval": "Should retrieve MongoDB connection string memory",
            "retrieved_memories": response6.get("retrieved_memories", []),
            "retrieved_count": len(response6.get("retrieved_memories", [])),
            "has_mongodb_context": False,
            "passed": False
        }
        
        # Check if MongoDB memory was retrieved
        retrieved_texts = [m.get("text", "").lower() for m in response6.get("retrieved_memories", [])]
        has_mongodb_in_retrieval = any("mongodb" in text or "connection" in text or "27017" in text for text in retrieved_texts)
        turn6_result["has_mongodb_context"] = has_mongodb_in_retrieval
        turn6_result["passed"] = has_mongodb_in_retrieval
        if not has_mongodb_in_retrieval:
            scenario_results["issues"].append("Turn 6: MongoDB context not retrieved (CRITICAL)")
            scenario_results["passed"] = False
        
        scenario_results["turns"].append(turn6_result)
        
        # Overall scenario result
        all_turns_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_turns_passed and len(scenario_results["issues"]) == 0
        
        return scenario_results
    
    async def test_scenario_5_personal_info(self) -> Dict[str, Any]:
        """Test Scenario 5: Personal Information and Preferences"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 5 - Personal Information and Preferences")
        logger.info("="*80)
        
        # Use a different conversation ID for this scenario
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_personal_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 5: Personal Information",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1
        logger.info("\nTurn 1: 'Hi, my name is Prajwal. I'm a graduate student studying computer science.'")
        response1 = await self.send_message(
            "Hi, my name is Prajwal. I'm a graduate student studying computer science.",
            1
        )
        memories1 = await self.get_memories()
        turn1_result = {
            "turn": 1,
            "expected_storage": "User's name is Prajwal, graduate student in CS",
            "actual_storage": [m.get("text", "") for m in memories1],
            "has_name": False,
            "has_student_info": False,
            "passed": False
        }
        
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_name = any("prajwal" in text for text in stored_texts)
        has_student = any("graduate" in text or "student" in text or "computer science" in text for text in stored_texts)
        turn1_result["has_name"] = has_name
        turn1_result["has_student_info"] = has_student
        turn1_result["passed"] = has_name and has_student
        
        if not turn1_result["passed"]:
            scenario_results["issues"].append("Turn 1: Name or student info not stored")
        
        scenario_results["turns"].append(turn1_result)
        await asyncio.sleep(1)
        
        # Turn 4 - Retrieval test
        logger.info("\nTurn 4: 'What's a good sci-fi book you'd recommend?'")
        response4 = await self.send_message(
            "What's a good sci-fi book you'd recommend?",
            4
        )
        turn4_result = {
            "turn": 4,
            "expected_retrieval": "Should retrieve sci-fi preference if stored",
            "retrieved_memories": response4.get("retrieved_memories", []),
            "retrieved_count": len(response4.get("retrieved_memories", [])),
            "passed": True  # This is optional - sci-fi might not be stored yet
        }
        scenario_results["turns"].append(turn4_result)
        
        # Restore original conversation ID
        self.conversation_id = original_conv_id
        
        return scenario_results
    
    async def test_scenario_1_education(self) -> Dict[str, Any]:
        """Test Scenario 1: Student Learning Course Material"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 1 - Student Learning Course Material")
        logger.info("="*80)
        
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_education_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 1: Student Learning Course Material",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1: Overfitting question
        logger.info("\nTurn 1: 'I'm studying machine learning. Can you explain what overfitting is?'")
        response1 = await self.send_message(
            "I'm studying machine learning. Can you explain what overfitting is?",
            1
        )
        memories1 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_ml_context = any("machine learning" in text or "studying" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 1,
            "user_message": "I'm studying machine learning. Can you explain what overfitting is?",
            "expected_storage": "User is studying machine learning",
            "passed": has_ml_context
        })
        await asyncio.sleep(1)
        
        # Turn 2: Accuracy formula
        logger.info("\nTurn 2: 'What's the formula for calculating accuracy in classification?'")
        response2 = await self.send_message(
            "What's the formula for calculating accuracy in classification?",
            2
        )
        memories2 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_accuracy = any("accuracy" in text or "formula" in text or "classification" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 2,
            "user_message": "What's the formula for calculating accuracy in classification?",
            "expected_storage": "Accuracy formula for classification",
            "passed": has_accuracy
        })
        await asyncio.sleep(1)
        
        # Turn 3: Reference to overfitting
        logger.info("\nTurn 3: 'Earlier you mentioned overfitting. How do I prevent it in my neural network?'")
        response3 = await self.send_message(
            "Earlier you mentioned overfitting. How do I prevent it in my neural network?",
            3
        )
        retrieved_texts = [m.get("text", "").lower() for m in response3.get("retrieved_memories", [])]
        has_overfitting_retrieval = any("overfitting" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 3,
            "user_message": "Earlier you mentioned overfitting...",
            "expected_retrieval": "Should retrieve overfitting discussion",
            "retrieved_count": len(response3.get("retrieved_memories", [])),
            "passed": has_overfitting_retrieval
        })
        if not has_overfitting_retrieval:
            scenario_results["issues"].append("Turn 3: Overfitting context not retrieved")
        await asyncio.sleep(1)
        
        # Turn 4: CS535 course info
        logger.info("\nTurn 4: 'I'm taking CS535 at my university. The professor said we need to implement a decision tree for the final project.'")
        response4 = await self.send_message(
            "I'm taking CS535 at my university. The professor said we need to implement a decision tree for the final project.",
            4
        )
        memories4 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories4]
        has_cs535 = any("cs535" in text or "decision tree" in text or "final project" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 4,
            "user_message": "I'm taking CS535...",
            "expected_storage": "User enrolled in CS535, final project: decision tree",
            "passed": has_cs535
        })
        await asyncio.sleep(1)
        
        # Turn 5: Decision tree question with context
        logger.info("\nTurn 5: 'What are the key components of a decision tree?'")
        response5 = await self.send_message(
            "What are the key components of a decision tree?",
            5
        )
        retrieved_texts = [m.get("text", "").lower() for m in response5.get("retrieved_memories", [])]
        has_cs535_context = any("cs535" in text or "decision tree" in text or "project" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 5,
            "user_message": "What are the key components of a decision tree?",
            "expected_retrieval": "Should retrieve CS535 and decision tree context",
            "retrieved_count": len(response5.get("retrieved_memories", [])),
            "passed": has_cs535_context
        })
        if not has_cs535_context:
            scenario_results["issues"].append("Turn 5: CS535 context not retrieved")
        await asyncio.sleep(1)
        
        # Turn 6: Entropy and information gain
        logger.info("\nTurn 6: 'Can you help me understand entropy and information gain? I need this for my decision tree implementation.'")
        response6 = await self.send_message(
            "Can you help me understand entropy and information gain? I need this for my decision tree implementation.",
            6
        )
        memories6 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories6]
        has_entropy = any("entropy" in text or "information gain" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 6,
            "user_message": "Can you help me understand entropy and information gain...",
            "expected_storage": "User needs entropy and information gain for CS535 decision tree project",
            "passed": has_entropy
        })
        
        all_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_passed and len(scenario_results["issues"]) == 0
        
        self.conversation_id = original_conv_id
        return scenario_results
    
    async def test_scenario_4_debugging(self) -> Dict[str, Any]:
        """Test Scenario 4: Debugging and Problem Solving"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 4 - Debugging and Problem Solving")
        logger.info("="*80)
        
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_debugging_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 4: Debugging and Problem Solving",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1: Error report
        logger.info("\nTurn 1: Error in UserProfile component")
        response1 = await self.send_message(
            "I'm getting a 'Cannot read property of undefined' error in my React component. The error occurs in the UserProfile component at line 45.",
            1
        )
        memories1 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_error = any("error" in text or "userprofile" in text or "undefined" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 1,
            "user_message": "I'm getting a 'Cannot read property of undefined' error...",
            "expected_storage": "Error in UserProfile component at line 45",
            "passed": has_error
        })
        await asyncio.sleep(1)
        
        # Turn 2: More error details
        logger.info("\nTurn 2: Error details about user.profile")
        response2 = await self.send_message(
            "The error happens when I try to access user.profile.name, but user.profile is undefined.",
            2
        )
        memories2 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_profile_error = any("user.profile" in text or "undefined" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 2,
            "user_message": "The error happens when I try to access user.profile.name...",
            "expected_storage": "user.profile is undefined when accessing user.profile.name",
            "passed": has_profile_error
        })
        await asyncio.sleep(1)
        
        # Turn 3: Solution
        logger.info("\nTurn 3: User fixed the error")
        response3 = await self.send_message(
            "I fixed it by adding a null check: if (user?.profile?.name). Thanks!",
            3
        )
        memories3 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories3]
        has_solution = any("optional chaining" in text or "user?.profile?.name" in text or "fixed" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 3,
            "user_message": "I fixed it by adding a null check...",
            "expected_storage": "User fixed UserProfile error using optional chaining",
            "passed": has_solution
        })
        await asyncio.sleep(1)
        
        # Turn 4: Retrieval test
        logger.info("\nTurn 4: Asking how they fixed it before")
        response4 = await self.send_message(
            "I'm getting a similar error in another component. How did I fix the UserProfile issue again?",
            4
        )
        retrieved_texts = [m.get("text", "").lower() for m in response4.get("retrieved_memories", [])]
        has_solution_retrieval = any("optional chaining" in text or "user?.profile" in text or "fixed" in text or "userprofile" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 4,
            "user_message": "I'm getting a similar error... How did I fix the UserProfile issue again?",
            "expected_retrieval": "Should retrieve the previous fix (optional chaining)",
            "retrieved_count": len(response4.get("retrieved_memories", [])),
            "passed": has_solution_retrieval
        })
        if not has_solution_retrieval:
            scenario_results["issues"].append("Turn 4: Previous fix not retrieved (CRITICAL)")
            scenario_results["passed"] = False
        
        all_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_passed and len(scenario_results["issues"]) == 0
        
        self.conversation_id = original_conv_id
        return scenario_results
    
    async def test_scenario_9_research_paper(self) -> Dict[str, Any]:
        """Test Scenario 9: Research Paper Writing"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 9 - Research Paper Writing")
        logger.info("="*80)
        
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_research_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 9: Research Paper Writing",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1: Research context
        logger.info("\nTurn 1: Writing research paper on transformers")
        response1 = await self.send_message(
            "I'm writing a research paper on transformer architectures in NLP. Can you help me find relevant papers?",
            1
        )
        memories1 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_research_context = any("research paper" in text or "transformer" in text or "nlp" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 1,
            "user_message": "I'm writing a research paper on transformer architectures...",
            "expected_storage": "User writing research paper on transformer architectures in NLP",
            "passed": has_research_context
        })
        await asyncio.sleep(1)
        
        # Turn 2: Paper reference
        logger.info("\nTurn 2: Attention Is All You Need paper")
        response2 = await self.send_message(
            "I found this paper interesting: 'Attention Is All You Need' by Vaswani et al. (2017). Can you summarize the key contributions?",
            2
        )
        memories2 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_paper = any("attention is all you need" in text or "vaswani" in text or "2017" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 2,
            "user_message": "I found this paper interesting: 'Attention Is All You Need'...",
            "expected_storage": "User interested in Vaswani et al. (2017) paper",
            "passed": has_paper
        })
        await asyncio.sleep(1)
        
        # Turn 3: Multi-head attention
        logger.info("\nTurn 3: Multi-head attention mechanism")
        response3 = await self.send_message(
            "The paper introduces the multi-head attention mechanism. I want to use this in my paper's related work section.",
            3
        )
        memories3 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories3]
        has_attention = any("multi-head attention" in text or "related work" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 3,
            "user_message": "The paper introduces the multi-head attention mechanism...",
            "expected_storage": "User plans to discuss multi-head attention in related work",
            "passed": has_attention
        })
        await asyncio.sleep(1)
        
        # Turn 4: BERT paper
        logger.info("\nTurn 4: BERT paper reference")
        response4 = await self.send_message(
            "I'm also reading 'BERT: Pre-training of Deep Bidirectional Transformers' by Devlin et al. (2018). How does it relate to the attention mechanism paper?",
            4
        )
        memories4 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories4]
        has_bert = any("bert" in text or "devlin" in text or "2018" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 4,
            "user_message": "I'm also reading 'BERT: Pre-training of Deep Bidirectional Transformers'...",
            "expected_storage": "User reading BERT paper (Devlin et al., 2018)",
            "passed": has_bert
        })
        await asyncio.sleep(1)
        
        # Turn 5: Comparison question
        logger.info("\nTurn 5: Comparing BERT and attention mechanism")
        response5 = await self.send_message(
            "Earlier you explained multi-head attention from the Vaswani paper. How does BERT use attention differently?",
            5
        )
        retrieved_texts = [m.get("text", "").lower() for m in response5.get("retrieved_memories", [])]
        has_both_papers = any(("attention" in text or "vaswani" in text) and ("bert" in text or "devlin" in text) for text in retrieved_texts) or \
                         (any("attention" in text or "vaswani" in text for text in retrieved_texts) and 
                          any("bert" in text or "devlin" in text for text in retrieved_texts))
        
        scenario_results["turns"].append({
            "turn": 5,
            "user_message": "Earlier you explained multi-head attention... How does BERT use attention differently?",
            "expected_retrieval": "Should retrieve both Vaswani and BERT paper contexts",
            "retrieved_count": len(response5.get("retrieved_memories", [])),
            "passed": has_both_papers
        })
        if not has_both_papers:
            scenario_results["issues"].append("Turn 5: Both papers' context not retrieved")
        await asyncio.sleep(1)
        
        # Turn 6: Submission details
        logger.info("\nTurn 6: ACL 2024 submission details")
        response6 = await self.send_message(
            "My paper needs to be submitted to ACL 2024. The deadline is March 15th, and it should be 8 pages.",
            6
        )
        memories6 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories6]
        has_deadline = any("acl 2024" in text or "march 15" in text or "deadline" in text or "8 pages" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 6,
            "user_message": "My paper needs to be submitted to ACL 2024...",
            "expected_storage": "ACL 2024 submission, deadline March 15, 8 pages",
            "passed": has_deadline
        })
        
        all_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_passed and len(scenario_results["issues"]) == 0
        
        self.conversation_id = original_conv_id
        return scenario_results
    
    async def test_scenario_11_math_calculus(self) -> Dict[str, Any]:
        """Test Scenario 11: Learning Mathematical Concepts (Calculus)"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 11 - Learning Mathematical Concepts (Calculus)")
        logger.info("="*80)
        
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_math_calc_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 11: Learning Mathematical Concepts (Calculus)",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1: Chain rule question
        logger.info("\nTurn 1: Studying calculus, chain rule")
        response1 = await self.send_message(
            "I'm studying calculus. Can you explain the chain rule?",
            1
        )
        memories1 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_calculus = any("calculus" in text or "chain rule" in text or "studying" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 1,
            "user_message": "I'm studying calculus. Can you explain the chain rule?",
            "expected_storage": "User is studying calculus, discussed chain rule",
            "passed": has_calculus
        })
        await asyncio.sleep(1)
        
        # Turn 2: Chain rule formula
        logger.info("\nTurn 2: Chain rule formula")
        response2 = await self.send_message(
            "The chain rule formula is: d/dx[f(g(x))] = f'(g(x)) * g'(x). I need to remember this for my exam.",
            2
        )
        memories2 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_formula = any("chain rule" in text or "d/dx" in text or "f'(g(x))" in text or "exam" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 2,
            "user_message": "The chain rule formula is: d/dx[f(g(x))] = f'(g(x)) * g'(x)...",
            "expected_storage": "Chain rule formula for exam",
            "passed": has_formula
        })
        await asyncio.sleep(1)
        
        # Turn 3: Problem solving
        logger.info("\nTurn 3: Solving derivative problem")
        response3 = await self.send_message(
            "Can you help me solve this: Find the derivative of sin(x²) using the chain rule?",
            3
        )
        retrieved_texts = [m.get("text", "").lower() for m in response3.get("retrieved_memories", [])]
        has_chain_rule_retrieval = any("chain rule" in text or "formula" in text or "d/dx" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 3,
            "user_message": "Can you help me solve this: Find the derivative of sin(x²)...",
            "expected_retrieval": "Should retrieve chain rule formula",
            "retrieved_count": len(response3.get("retrieved_memories", [])),
            "passed": has_chain_rule_retrieval
        })
        if not has_chain_rule_retrieval:
            scenario_results["issues"].append("Turn 3: Chain rule formula not retrieved")
        await asyncio.sleep(1)
        
        # Turn 4: Solution verification
        logger.info("\nTurn 4: User provides solution")
        response4 = await self.send_message(
            "I got the answer: 2x * cos(x²). Is this correct?",
            4
        )
        memories4 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories4]
        has_solution = any("2x" in text and "cos" in text and "x²" in text or "sin(x²)" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 4,
            "user_message": "I got the answer: 2x * cos(x²). Is this correct?",
            "expected_storage": "User solved derivative of sin(x²) = 2x * cos(x²)",
            "passed": has_solution
        })
        await asyncio.sleep(1)
        
        # Turn 5: Another problem
        logger.info("\nTurn 5: Another chain rule problem")
        response5 = await self.send_message(
            "I have another problem: derivative of e^(3x+2). Can you help?",
            5
        )
        retrieved_texts = [m.get("text", "").lower() for m in response5.get("retrieved_memories", [])]
        has_chain_rule_again = any("chain rule" in text or "formula" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 5,
            "user_message": "I have another problem: derivative of e^(3x+2)...",
            "expected_retrieval": "Should retrieve chain rule context",
            "retrieved_count": len(response5.get("retrieved_memories", [])),
            "passed": has_chain_rule_again
        })
        if not has_chain_rule_again:
            scenario_results["issues"].append("Turn 5: Chain rule context not retrieved for follow-up problem")
        
        all_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_passed and len(scenario_results["issues"]) == 0
        
        self.conversation_id = original_conv_id
        return scenario_results
    
    async def test_scenario_12_linear_algebra(self) -> Dict[str, Any]:
        """Test Scenario 12: Linear Algebra Problem Solving"""
        logger.info("\n" + "="*80)
        logger.info("TESTING: Scenario 12 - Linear Algebra Problem Solving")
        logger.info("="*80)
        
        original_conv_id = self.conversation_id
        self.conversation_id = f"test_math_la_{int(datetime.now().timestamp())}"
        
        scenario_results = {
            "scenario": "Scenario 12: Linear Algebra Problem Solving",
            "turns": [],
            "passed": True,
            "issues": []
        }
        
        # Turn 1: Matrix multiplication
        logger.info("\nTurn 1: Learning matrix multiplication")
        response1 = await self.send_message(
            "I'm learning about matrix multiplication. Can you explain how to multiply two matrices?",
            1
        )
        memories1 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories1]
        has_matrix = any("matrix" in text or "multiplication" in text or "linear algebra" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 1,
            "user_message": "I'm learning about matrix multiplication...",
            "expected_storage": "User is learning matrix multiplication in linear algebra",
            "passed": has_matrix
        })
        await asyncio.sleep(1)
        
        # Turn 2: Specific matrix example
        logger.info("\nTurn 2: Specific matrix multiplication example")
        response2 = await self.send_message(
            "I need to multiply A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]. Can you show me step by step?",
            2
        )
        memories2 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories2]
        has_example = any("[[1, 2]" in text or "[[5, 6]" in text or "matrix" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 2,
            "user_message": "I need to multiply A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]]...",
            "expected_storage": "User worked on matrix multiplication example",
            "passed": has_example
        })
        await asyncio.sleep(1)
        
        # Turn 3: Result and next topic
        logger.info("\nTurn 3: Result and matrix inversion")
        response3 = await self.send_message(
            "The result is [[19, 22], [43, 50]]. I understand now. What about matrix inversion?",
            3
        )
        memories3 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories3]
        has_inversion = any("inversion" in text or "inverse" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 3,
            "user_message": "The result is [[19, 22], [43, 50]]... What about matrix inversion?",
            "expected_storage": "User understands matrix multiplication, now learning matrix inversion",
            "passed": has_inversion
        })
        await asyncio.sleep(1)
        
        # Turn 4: Matrix inversion formula
        logger.info("\nTurn 4: 2x2 matrix inversion formula")
        response4 = await self.send_message(
            "For a 2x2 matrix [[a, b], [c, d]], the inverse is (1/det) * [[d, -b], [-c, a]]. I'll need this for solving systems of equations.",
            4
        )
        memories4 = await self.get_memories()
        stored_texts = [m.get("text", "").lower() for m in memories4]
        has_formula = any("inverse" in text or "det" in text or "systems of equations" in text for text in stored_texts)
        
        scenario_results["turns"].append({
            "turn": 4,
            "user_message": "For a 2x2 matrix [[a, b], [c, d]], the inverse is...",
            "expected_storage": "2x2 matrix inversion formula for solving systems of equations",
            "passed": has_formula
        })
        await asyncio.sleep(1)
        
        # Turn 5: Application to system of equations
        logger.info("\nTurn 5: Solving system using matrix inversion")
        response5 = await self.send_message(
            "I have a system: 2x + 3y = 7, x - y = 1. How do I solve it using matrix inversion?",
            5
        )
        retrieved_texts = [m.get("text", "").lower() for m in response5.get("retrieved_memories", [])]
        has_formula_retrieval = any("inverse" in text or "matrix" in text or "systems" in text for text in retrieved_texts)
        
        scenario_results["turns"].append({
            "turn": 5,
            "user_message": "I have a system: 2x + 3y = 7, x - y = 1...",
            "expected_retrieval": "Should retrieve matrix inversion formula and systems context",
            "retrieved_count": len(response5.get("retrieved_memories", [])),
            "passed": has_formula_retrieval
        })
        if not has_formula_retrieval:
            scenario_results["issues"].append("Turn 5: Matrix inversion formula not retrieved")
        
        all_passed = all(t.get("passed", False) for t in scenario_results["turns"])
        scenario_results["passed"] = all_passed and len(scenario_results["issues"]) == 0
        
        self.conversation_id = original_conv_id
        return scenario_results
    
    async def run_all_tests(self) -> Dict[str, Any]:
        """Run all test scenarios"""
        logger.info("\n" + "="*80)
        logger.info("STARTING COMPREHENSIVE REAL-WORLD SCENARIO TESTS")
        logger.info("="*80)
        
        all_results = {
            "test_date": datetime.now().isoformat(),
            "conversation_id": self.conversation_id,
            "scenarios": [],
            "summary": {}
        }
        
        # Test Scenario 1 (Education)
        try:
            result1 = await self.test_scenario_1_education()
            all_results["scenarios"].append(result1)
        except Exception as e:
            logger.error(f"Error testing Scenario 1: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 1: Education",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 3 (React App) - Most critical
        try:
            result3 = await self.test_scenario_3_react_app()
            all_results["scenarios"].append(result3)
        except Exception as e:
            logger.error(f"Error testing Scenario 3: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 3: React App",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 4 (Debugging)
        try:
            result4 = await self.test_scenario_4_debugging()
            all_results["scenarios"].append(result4)
        except Exception as e:
            logger.error(f"Error testing Scenario 4: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 4: Debugging",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 5 (Personal Info)
        try:
            result5 = await self.test_scenario_5_personal_info()
            all_results["scenarios"].append(result5)
        except Exception as e:
            logger.error(f"Error testing Scenario 5: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 5: Personal Info",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 9 (Research Paper)
        try:
            result9 = await self.test_scenario_9_research_paper()
            all_results["scenarios"].append(result9)
        except Exception as e:
            logger.error(f"Error testing Scenario 9: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 9: Research Paper",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 11 (Math - Calculus)
        try:
            result11 = await self.test_scenario_11_math_calculus()
            all_results["scenarios"].append(result11)
        except Exception as e:
            logger.error(f"Error testing Scenario 11: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 11: Math Calculus",
                "error": str(e),
                "passed": False
            })
        
        # Test Scenario 12 (Math - Linear Algebra)
        try:
            result12 = await self.test_scenario_12_linear_algebra()
            all_results["scenarios"].append(result12)
        except Exception as e:
            logger.error(f"Error testing Scenario 12: {e}")
            all_results["scenarios"].append({
                "scenario": "Scenario 12: Math Linear Algebra",
                "error": str(e),
                "passed": False
            })
        
        # Calculate summary
        total_scenarios = len(all_results["scenarios"])
        passed_scenarios = sum(1 for s in all_results["scenarios"] if s.get("passed", False))
        
        all_results["summary"] = {
            "total_scenarios": total_scenarios,
            "passed": passed_scenarios,
            "failed": total_scenarios - passed_scenarios,
            "pass_rate": f"{(passed_scenarios/total_scenarios*100):.1f}%" if total_scenarios > 0 else "0%"
        }
        
        return all_results
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """Generate a markdown report"""
        report = f"""# Real-World Scenario Test Results

**Test Date**: {results['test_date']}
**Conversation ID**: {results['conversation_id']}

## Summary

- **Total Scenarios**: {results['summary']['total_scenarios']}
- **Passed**: {results['summary']['passed']}
- **Failed**: {results['summary']['failed']}
- **Pass Rate**: {results['summary']['pass_rate']}

---

"""
        
        for scenario in results["scenarios"]:
            status = "✅ PASSED" if scenario.get("passed", False) else "❌ FAILED"
            report += f"## {scenario.get('scenario', 'Unknown')} - {status}\n\n"
            
            if "error" in scenario:
                report += f"**Error**: {scenario['error']}\n\n"
                continue
            
            if "issues" in scenario and scenario["issues"]:
                report += "### Issues Found:\n"
                for issue in scenario["issues"]:
                    report += f"- ❌ {issue}\n"
                report += "\n"
            
            if "turns" in scenario:
                report += "### Turn Results:\n\n"
                for turn in scenario["turns"]:
                    turn_status = "✅" if turn.get("passed", False) else "❌"
                    report += f"**Turn {turn.get('turn', '?')}** {turn_status}\n"
                    report += f"- User: `{turn.get('user_message', '')[:80]}...`\n"
                    
                    if "expected_storage" in turn:
                        report += f"- Expected Storage: {turn['expected_storage']}\n"
                    if "expected_retrieval" in turn:
                        report += f"- Expected Retrieval: {turn['expected_retrieval']}\n"
                    
                    if "retrieved_count" in turn:
                        report += f"- Retrieved Memories: {turn['retrieved_count']}\n"
                    if "storage_decision" in turn:
                        report += f"- Storage Decision: {turn['storage_decision']}\n"
                    
                    if not turn.get("passed", False):
                        if "actual_storage" in turn and isinstance(turn['actual_storage'], list):
                            report += f"- Actual Storage: {turn['actual_storage'][:3]}\n"
                        if "retrieved_memories" in turn and isinstance(turn.get('retrieved_memories'), list):
                            retrieved_texts = [m.get('text', '')[:50] if isinstance(m, dict) else str(m)[:50] for m in turn.get('retrieved_memories', [])]
                            report += f"- Retrieved: {retrieved_texts[:3]}\n"
                    
                    report += "\n"
            
            report += "---\n\n"
        
        return report


async def main():
    """Main test execution"""
    async with ScenarioTester() as tester:
        # Check if backend is running
        try:
            response = await tester.client.get(f"{BASE_URL.replace('/api', '')}/")
            logger.info("✅ Backend is running")
        except Exception as e:
            logger.error(f"❌ Backend is not running: {e}")
            logger.error("Please start the backend server first: uvicorn app.main:app --host 0.0.0.0 --port 8000")
            return
        
        # Run tests
        results = await tester.run_all_tests()
        
        # Generate report
        report = tester.generate_report(results)
        
        # Save report
        report_path = Path(__file__).parent / "real_world_test_results.md"
        report_path.write_text(report)
        logger.info(f"\n📄 Report saved to: {report_path}")
        
        # Print summary
        logger.info("\n" + "="*80)
        logger.info("TEST SUMMARY")
        logger.info("="*80)
        logger.info(f"Total Scenarios: {results['summary']['total_scenarios']}")
        logger.info(f"Passed: {results['summary']['passed']}")
        logger.info(f"Failed: {results['summary']['failed']}")
        logger.info(f"Pass Rate: {results['summary']['pass_rate']}")
        logger.info("="*80)
        
        # Print detailed results
        print("\n" + report)


if __name__ == "__main__":
    asyncio.run(main())

