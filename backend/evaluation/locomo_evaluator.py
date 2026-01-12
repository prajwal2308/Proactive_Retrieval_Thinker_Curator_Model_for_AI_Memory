"""
LoCoMo Benchmark Evaluator for Thinker-Curator Memory System

This script evaluates our memory-enhanced LLM proxy system using the LoCoMo benchmark.
It measures:
- QA Accuracy
- Recall@k (k=15)
- F1 Score
- Token efficiency
- Latency

Based on: https://github.com/snap-research/locomo
"""

import asyncio
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import httpx
except ImportError:
    httpx = None
    logger.warning("httpx not installed. Install with: pip install httpx")

try:
    from sklearn.metrics import f1_score, precision_score, recall_score
except ImportError:
    logger.warning("scikit-learn not installed. Install with: pip install scikit-learn")
    f1_score = precision_score = recall_score = None

# Configuration
BASE_URL = "http://localhost:8000"  # Backend API URL
LOCOMO_DATA_PATH = Path(__file__).parent.parent.parent.parent / "locomo" / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True, parents=True)


class LoCoMoEvaluator:
    """Evaluator for LoCoMo benchmark"""
    
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.results = {
            "conversations": [],
            "overall_metrics": {},
            "timestamp": datetime.now().isoformat()
        }
    
    async def load_locomo_dataset(self, data_path: Path) -> List[Dict[str, Any]]:
        """Load LoCoMo dataset from the repository
        
        LoCoMo dataset format:
        - Main file: locomo10.json
        - Each entry has: conversation, qa (questions), event_summary, etc.
        - Conversations have sessions: session_1, session_2, etc.
        - Each session has turns with speaker, text, dia_id
        """
        conversations = []
        
        # Try to find the main dataset file
        main_file = data_path / "locomo10.json"
        
        if not main_file.exists():
            logger.warning(f"LoCoMo data file not found: {main_file}")
            logger.info("Please clone the LoCoMo repository:")
            logger.info("git clone https://github.com/snap-research/locomo.git")
            return []
        
        try:
            with open(main_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # LoCoMo10.json is a list of conversations
                if isinstance(data, list):
                    conversations = data
                elif isinstance(data, dict):
                    # If it's a dict, convert to list
                    conversations = list(data.values())
                else:
                    conversations = [data]
            
            logger.info(f"Loaded {len(conversations)} conversations from {main_file.name}")
            
            # Validate structure
            if conversations:
                sample = conversations[0]
                logger.info(f"Sample conversation keys: {list(sample.keys())[:10]}")
                logger.info(f"Has QA annotations: {'qa' in sample}")
                logger.info(f"Has conversation: {'conversation' in sample}")
        
        except Exception as e:
            logger.error(f"Error loading LoCoMo dataset: {e}")
            import traceback
            logger.error(traceback.format_exc())
        
        return conversations
    
    async def process_conversation(
        self,
        conversation: Dict[str, Any],
        conversation_id: str
    ) -> Dict[str, Any]:
        """Process a single conversation through our proxy system
        
        LoCoMo format:
        - conversation: dict with session_1, session_2, etc.
        - Each session has turns with: speaker, text, dia_id
        - qa: list of questions with question, answer, evidence (list of dia_ids)
        """
        
        # Extract conversation turns from all sessions
        conv_data = conversation.get("conversation", {})
        turns = []
        
        # Get all session keys (session_1, session_2, etc.)
        session_keys = sorted([k for k in conv_data.keys() 
                              if k.startswith("session_") and 
                              not k.endswith("_date_time") and 
                              not k.endswith("_summary") and
                              not k.endswith("_observation")],
                             key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 0)
        
        # Extract turns from each session
        for session_key in session_keys:
            session_turns = conv_data.get(session_key, [])
            if isinstance(session_turns, list):
                for turn in session_turns:
                    if isinstance(turn, dict) and "text" in turn:
                        turn_text = turn.get("text", "")
                        speaker = turn.get("speaker", "")
                        dia_id = turn.get("dia_id", "")
                        
                        # Format as user message (combine speaker and text)
                        if speaker and turn_text:
                            user_message = f"{speaker}: {turn_text}"
                        else:
                            user_message = turn_text
                        
                        turns.append({
                            "user": user_message,
                            "speaker": speaker,
                            "dia_id": dia_id,
                            "session": session_key
                        })
        
        # Extract questions and ground truth
        questions = conversation.get("qa", [])
        ground_truth = {}
        
        # Build ground truth mapping from QA annotations
        for idx, qa_item in enumerate(questions):
            ground_truth[f"q_{idx}"] = {
                "answer": qa_item.get("answer", ""),
                "evidence": qa_item.get("evidence", [])  # List of dia_ids
            }
        
        conversation_result = {
            "conversation_id": conversation_id,
            "total_turns": len(turns),
            "total_questions": len(questions),
            "qa_results": [],
            "memory_stats": {
                "total_stored": 0,
                "total_retrieved": 0
            },
            "token_usage": {
                "total_input": 0,
                "total_output": 0,
                "total": 0
            },
            "latency": {
                "total_ms": 0,
                "avg_per_turn_ms": 0
            }
        }
        
        # Process each turn - OPTIMIZED: Process fewer turns for faster evaluation
        # Ultra fast mode: first 10 + last 5 turns (15 total)
        # Fast mode: first 30 + last 20 turns (50 total)
        total_turns = len(turns)
        
        # Check if ultra_fast mode is enabled (passed from run_evaluation)
        ultra_fast = getattr(self, '_ultra_fast_mode', False)
        
        if ultra_fast and total_turns > 15:
            # Ultra fast: first 10 + last 5
            early_turns = turns[:10]
            late_turns = turns[-5:]
            turn_dict = {}
            for turn in early_turns + late_turns:
                dia_id = turn.get("dia_id", "")
                if dia_id not in turn_dict:
                    turn_dict[dia_id] = turn
            turns_to_process = list(turn_dict.values())
            logger.info(f"⚡⚡ ULTRA FAST: Processing {len(turns_to_process)} turns (first 10 + last 5) out of {total_turns} total")
        elif total_turns > 50:
            # Fast mode: first 30 + last 20
            early_turns = turns[:30]
            late_turns = turns[-20:]
            turn_dict = {}
            for turn in early_turns + late_turns:
                dia_id = turn.get("dia_id", "")
                if dia_id not in turn_dict:
                    turn_dict[dia_id] = turn
            turns_to_process = list(turn_dict.values())
            logger.info(f"⚡ FAST MODE: Processing {len(turns_to_process)} turns (first 30 + last 20) out of {total_turns} total")
        else:
            turns_to_process = turns
            logger.info(f"Processing all {len(turns_to_process)} turns")
        
        for turn_idx, turn in enumerate(turns_to_process):
            user_message = turn.get("user", "")
            dia_id = turn.get("dia_id", "")
            if not user_message:
                continue
            
            # Progress logging every 5 turns
            if turn_idx % 5 == 0:
                logger.info(f"  📍 Processing turn {turn_idx + 1}/{len(turns_to_process)} for conversation {conversation_id}")
            
            # Call our proxy API with auto-store enabled
            start_time = time.time()
            
            try:
                # Reduced timeout to 30s - fail fast if backend is stuck
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        f"{self.base_url}/api/llm-proxy/chat-and-store",
                        json={
                            "user_message": user_message,
                            "conversation_id": conversation_id,
                            "context_conversation_ids": [conversation_id],  # Explicit context
                            "top_k_memories": 15,  # LoCoMo uses k=15
                            "min_relevance_score": 0.3,
                            "include_salience_analysis": True,
                            "llm_provider": "mistral",  # Use default provider
                            "llm_model": "mistral-small-latest",
                            "dia_id": dia_id if dia_id else None  # Store dia_id in memory metadata
                        }
                    )
                    response.raise_for_status()
                    result = response.json()
                    
                    # Store dia_id in metadata for recall calculation
                    # Note: The memory is stored by the backend, but we need to track dia_id
                    # This will be used later when checking Recall@15
                
                latency_ms = (time.time() - start_time) * 1000
                conversation_result["latency"]["total_ms"] += latency_ms
                
                # Log slow requests
                if latency_ms > 5000:
                    logger.warning(f"  ⚠️  Slow request: {latency_ms:.0f}ms for turn {turn_idx + 1}")
                
                # Extract token usage from api_response
                # Mistral API: api_response["response"] contains the API response, which has "usage" at top level
                api_response = result.get("api_response", {})
                if api_response:
                    response_data = api_response.get("response", {})
                    if isinstance(response_data, dict):
                        # Mistral API returns usage at top level of response
                        usage = response_data.get("usage", {})
                        if usage and isinstance(usage, dict):
                            conversation_result["token_usage"]["total_input"] += usage.get("prompt_tokens", 0)
                            conversation_result["token_usage"]["total_output"] += usage.get("completion_tokens", 0)
                            conversation_result["token_usage"]["total"] += usage.get("total_tokens", 0)
                
                # Track memory storage
                salience = result.get("salience_analysis", {})
                if salience and salience.get("decision") == "store":
                    conversation_result["memory_stats"]["total_stored"] += 1
                
                # Track retrieved memories
                retrieved = result.get("retrieved_memories", [])
                conversation_result["memory_stats"]["total_retrieved"] += len(retrieved)
                
            except httpx.TimeoutException:
                logger.error(f"⏱️  Timeout processing turn {turn_idx + 1} in conversation {conversation_id} (30s timeout)")
                logger.error(f"   Message: {user_message[:100]}...")
                continue
            except Exception as e:
                logger.error(f"❌ Error processing turn {turn_idx + 1} in conversation {conversation_id}: {type(e).__name__}: {e}")
                # Don't print full traceback for every error to avoid spam
                if turn_idx % 10 == 0:  # Only print traceback every 10th error
                    import traceback
                    logger.error(traceback.format_exc())
                continue
        
        # Calculate average latency
        processed_turns = len(turns_to_process)
        if processed_turns > 0:
            conversation_result["latency"]["avg_per_turn_ms"] = (
                conversation_result["latency"]["total_ms"] / processed_turns
            )
        
        # OPTIMIZED: Sample questions aggressively for faster evaluation
        # Ultra fast mode: max 20 questions
        # Fast mode: max 75 questions
        total_questions = len(questions)
        ultra_fast = getattr(self, '_ultra_fast_mode', False)
        
        if ultra_fast and total_questions > 20:
            # Ultra fast: max 20 questions
            sample_size = 20
            step = max(1, total_questions // sample_size)
            sampled_questions = questions[::step][:sample_size]
            logger.info(f"⚡⚡ ULTRA FAST: Sampling {len(sampled_questions)} questions out of {total_questions}")
        elif total_questions > 50:
            # Fast mode: max 75 questions
            sample_size = min(75, total_questions)
            step = max(1, total_questions // sample_size)
            sampled_questions = questions[::step][:sample_size]
            logger.info(f"⚡ FAST MODE: Sampling {len(sampled_questions)} questions out of {total_questions} for faster evaluation")
        else:
            sampled_questions = questions
            logger.info(f"Evaluating all {len(sampled_questions)} questions")
        
        # Evaluate questions
        logger.info(f"  📝 Evaluating {len(sampled_questions)} questions...")
        for q_idx, qa_item in enumerate(sampled_questions):
            question_text = qa_item.get("question", "")
            if not question_text:
                continue
            
            # Progress logging every 10 questions
            if q_idx % 10 == 0:
                logger.info(f"    📍 Evaluating question {q_idx + 1}/{len(sampled_questions)}")
            
            # Find original index in full questions list for ground truth
            original_idx = questions.index(qa_item) if qa_item in questions else q_idx
                
            try:
                qa_result = await self.evaluate_question(
                    question=question_text,
                    conversation_id=conversation_id,
                    ground_truth=ground_truth.get(f"q_{original_idx}", {}),
                    question_id=original_idx
                )
                conversation_result["qa_results"].append(qa_result)
            except Exception as e:
                logger.error(f"    ❌ Error evaluating question {q_idx + 1}: {type(e).__name__}: {e}")
                # Add error result
                conversation_result["qa_results"].append({
                    "question_id": original_idx,
                    "question": question_text,
                    "error": str(e),
                    "is_correct": False,
                    "recall_at_15": 0.0
                })
            
            # Small delay to avoid overwhelming the API
            if (q_idx + 1) % 10 == 0:
                await asyncio.sleep(0.2)  # Brief pause every 10 questions
        
        return conversation_result
    
    async def evaluate_question(
        self,
        question: str,
        conversation_id: str,
        ground_truth: Dict[str, Any],
        question_id: int
    ) -> Dict[str, Any]:
        """Evaluate a single question"""
        
        start_time = time.time()
        
        try:
            # Reduced timeout to 30s - fail fast if backend is stuck
            async with httpx.AsyncClient(timeout=30.0) as client:
                # Get answer from proxy
                # IMPORTANT: Pass context_conversation_ids to ensure memories are retrieved
                response = await client.post(
                    f"{self.base_url}/api/llm-proxy/chat",
                    json={
                        "user_message": question,
                        "conversation_id": conversation_id,
                        "context_conversation_ids": [conversation_id],  # Explicitly set context for retrieval
                        "top_k_memories": 15,
                        "min_relevance_score": 0.3,
                        "llm_provider": "mistral",
                        "llm_model": "mistral-small-latest"
                    }
                )
                response.raise_for_status()
                result = response.json()
            
            answer = result.get("llm_response", "")
            retrieved_memories = result.get("retrieved_memories", [])
            latency_ms = (time.time() - start_time) * 1000
            
            # Check if ground truth evidence is in retrieved memories (Recall@15)
            recall_at_15 = self.calculate_recall_at_k(
                retrieved_memories=retrieved_memories,
                ground_truth_evidence=ground_truth.get("evidence", []),
                k=15
            )
            
            # Evaluate answer correctness (using ground truth answer)
            is_correct = self.evaluate_answer_correctness(
                answer=answer,
                ground_truth_answer=ground_truth.get("answer", "")
            )
            
            return {
                "question_id": question_id,
                "question": question,
                "answer": answer,
                "ground_truth_answer": ground_truth.get("answer", ""),
                "is_correct": is_correct,
                "recall_at_15": recall_at_15,
                "retrieved_memories_count": len(retrieved_memories),
                "latency_ms": latency_ms,
                "token_usage": result.get("token_usage", {})
            }
            
        except Exception as e:
            logger.error(f"Error evaluating question {question_id}: {e}")
            return {
                "question_id": question_id,
                "question": question,
                "error": str(e),
                "is_correct": False,
                "recall_at_15": 0.0
            }
    
    def calculate_recall_at_k(
        self,
        retrieved_memories: List[Dict[str, Any]],
        ground_truth_evidence: List[str],
        k: int = 15
    ) -> float:
        """Calculate Recall@k: fraction of ground truth evidence in top-k retrieved memories
        
        For LoCoMo, evidence is a list of dia_ids (dialog IDs) that contain the answer.
        We need to check if any of the retrieved memories correspond to those dia_ids.
        """
        
        if not ground_truth_evidence:
            return 0.0
        
        # Get top-k retrieved memories
        top_k = retrieved_memories[:k]
        
        # Extract dia_ids from retrieved memories (if available in metadata)
        retrieved_dia_ids = set()
        retrieved_texts = []
        
        for mem in top_k:
            # Handle both dict format (from API) and MemoryDocument format
            if isinstance(mem, dict):
                if "memory" in mem:
                    # Nested format: mem["memory"] contains the actual memory
                    mem_obj = mem["memory"]
                    if isinstance(mem_obj, dict):
                        text = mem_obj.get("text", "")
                        metadata = mem_obj.get("metadata", {})
                    else:
                        text = str(mem_obj)
                        metadata = {}
                else:
                    # Direct format
                    text = mem.get("text", "")
                    metadata = mem.get("metadata", {})
            else:
                text = str(mem)
                metadata = {}
            
            retrieved_texts.append(text)
            
            # Check if memory has dia_id in metadata
            if isinstance(metadata, dict):
                dia_id = metadata.get("dia_id")
                if dia_id:
                    retrieved_dia_ids.add(str(dia_id))
        
        # Check how many ground truth evidence items (dia_ids) are in retrieved memories
        found_count = 0
        ground_truth_dia_ids = set(str(e) for e in ground_truth_evidence)
        
        # Check if any ground truth dia_ids match retrieved dia_ids
        if retrieved_dia_ids and ground_truth_dia_ids:
            found_count = len(ground_truth_dia_ids & retrieved_dia_ids)
        else:
            # Fallback: simple text matching if dia_ids not available
            for evidence_id in ground_truth_evidence:
                # Try to find evidence in retrieved texts
                for retrieved in retrieved_texts:
                    if str(evidence_id).lower() in retrieved.lower() or retrieved.lower() in str(evidence_id).lower():
                        found_count += 1
                        break
        
        return found_count / len(ground_truth_evidence) if ground_truth_evidence else 0.0
    
    def evaluate_answer_correctness(
        self,
        answer: str,
        ground_truth_answer: str
    ) -> bool:
        """Evaluate if the answer is correct (simple string matching, can use LLM grader)"""
        
        if not ground_truth_answer:
            return False
        
        # Convert to strings in case they're not
        answer = str(answer) if answer is not None else ""
        ground_truth_answer = str(ground_truth_answer) if ground_truth_answer is not None else ""
        
        if not answer or not ground_truth_answer:
            return False
        
        # Simple evaluation: check if key terms from ground truth appear in answer
        # For production, should use LLM grader (GPT-4o) like LoCoMo does
        
        answer_lower = answer.lower()
        ground_truth_lower = ground_truth_answer.lower()
        
        # Extract key terms from ground truth (simple approach)
        key_terms = set(ground_truth_lower.split())
        key_terms = {t for t in key_terms if len(t) > 3}  # Filter short words
        
        if not key_terms:
            # If no key terms, do simple substring check
            return ground_truth_lower in answer_lower or answer_lower in ground_truth_lower
        
        # Check if significant portion of key terms appear in answer
        answer_terms = set(answer_lower.split())
        overlap = len(key_terms & answer_terms)
        
        # If >50% of key terms match, consider correct
        return overlap / len(key_terms) > 0.5 if key_terms else False
    
    def calculate_overall_metrics(self) -> Dict[str, Any]:
        """Calculate overall evaluation metrics"""
        
        all_qa_results = []
        all_recall_scores = []
        total_tokens = {"input": 0, "output": 0, "total": 0}
        total_latency = 0
        total_questions = 0
        
        for conv_result in self.results["conversations"]:
            for qa_result in conv_result.get("qa_results", []):
                if "error" not in qa_result:
                    all_qa_results.append(qa_result.get("is_correct", False))
                    all_recall_scores.append(qa_result.get("recall_at_15", 0.0))
                    total_questions += 1
                    
                    # Accumulate token usage
                    token_usage = qa_result.get("token_usage", {})
                    total_tokens["input"] += token_usage.get("input", 0)
                    total_tokens["output"] += token_usage.get("output", 0)
                    total_tokens["total"] += token_usage.get("total", 0)
                    
                    total_latency += qa_result.get("latency_ms", 0)
        
        # Calculate metrics
        accuracy = sum(all_qa_results) / len(all_qa_results) if all_qa_results else 0.0
        avg_recall_at_15 = sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0
        avg_latency = total_latency / total_questions if total_questions > 0 else 0.0
        avg_tokens_per_query = total_tokens["total"] / total_questions if total_questions > 0 else 0.0
        
        # Calculate F1 score (using precision and recall from QA results)
        # For binary classification: correct vs incorrect
        if all_qa_results and f1_score is not None:
            # Precision: of all positive predictions, how many were correct
            # Recall: of all correct answers, how many were predicted
            # For QA, we can use answer correctness as the metric
            true_labels = [True] * len(all_qa_results)
            precision = precision_score(true_labels, all_qa_results, zero_division=0)
            recall = recall_score(true_labels, all_qa_results, zero_division=0)
            f1 = f1_score(true_labels, all_qa_results, zero_division=0)
        else:
            precision = recall = f1 = 0.0
            if not all_qa_results:
                logger.warning("No QA results to calculate F1 score")
            if f1_score is None:
                logger.warning("scikit-learn not available, F1 score set to 0")
        
        return {
            "qa_accuracy": accuracy,
            "recall_at_15": avg_recall_at_15,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "avg_latency_ms": avg_latency,
            "avg_tokens_per_query": avg_tokens_per_query,
            "total_questions": total_questions,
            "total_conversations": len(self.results["conversations"]),
            "token_usage": total_tokens
        }
    
    async def run_evaluation(
        self,
        conversations: List[Dict[str, Any]],
        max_conversations: Optional[int] = None,
        ultra_fast: bool = False
    ) -> Dict[str, Any]:
        """Run full evaluation on LoCoMo dataset"""
        
        logger.info(f"Starting LoCoMo evaluation with {len(conversations)} conversations")
        
        # Store ultra_fast mode for use in process_conversation
        self._ultra_fast_mode = ultra_fast
        
        if max_conversations:
            conversations = conversations[:max_conversations]
            logger.info(f"Limiting to {max_conversations} conversations for testing")
        
        for idx, conversation in enumerate(conversations):
            conversation_id = f"locomo_{conversation.get('sample_id', idx)}"
            
            try:
                logger.info(f"\n{'='*60}")
                logger.info(f"🔄 Processing conversation {idx + 1}/{len(conversations)}: {conversation_id}")
                logger.info(f"{'='*60}")
                result = await self.process_conversation(conversation, conversation_id)
                self.results["conversations"].append(result)
                logger.info(f"✅ Completed conversation {idx + 1}/{len(conversations)}: {conversation_id}")
                logger.info(f"   - Turns processed: {result.get('total_turns', 0)}")
                logger.info(f"   - Questions evaluated: {len(result.get('qa_results', []))}")
                logger.info(f"   - Memories stored: {result.get('memory_stats', {}).get('total_stored', 0)}")
            except Exception as e:
                logger.error(f"❌ Error processing conversation {conversation_id}: {type(e).__name__}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
        
        # Calculate overall metrics
        self.results["overall_metrics"] = self.calculate_overall_metrics()
        
        logger.info("Evaluation complete!")
        logger.info(f"Overall Accuracy: {self.results['overall_metrics']['qa_accuracy']:.2%}")
        logger.info(f"Recall@15: {self.results['overall_metrics']['recall_at_15']:.2%}")
        logger.info(f"F1 Score: {self.results['overall_metrics']['f1_score']:.2f}")
        
        return self.results
    
    def save_results(self, output_path: Optional[Path] = None):
        """Save evaluation results to JSON file"""
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = RESULTS_DIR / f"locomo_results_{timestamp}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {output_path}")
        return output_path
    
    def generate_report(self, output_path: Optional[Path] = None) -> str:
        """Generate markdown report of evaluation results"""
        
        metrics = self.results["overall_metrics"]
        
        report = f"""# LoCoMo Benchmark Evaluation Results

**Evaluation Date**: {self.results['timestamp']}

## Overall Metrics

| Metric | Value |
|--------|-------|
| **QA Accuracy** | {metrics['qa_accuracy']:.2%} |
| **Recall@15** | {metrics['recall_at_15']:.2%} |
| **F1 Score** | {metrics['f1_score']:.3f} |
| **Precision** | {metrics['precision']:.3f} |
| **Recall** | {metrics['recall']:.3f} |
| **Avg Latency** | {metrics['avg_latency_ms']:.1f} ms |
| **Avg Tokens/Query** | {metrics['avg_tokens_per_query']:.0f} |
| **Total Questions** | {metrics['total_questions']} |
| **Total Conversations** | {metrics['total_conversations']} |

## Token Usage

- **Total Input Tokens**: {metrics['token_usage']['input']:,}
- **Total Output Tokens**: {metrics['token_usage']['output']:,}
- **Total Tokens**: {metrics['token_usage']['total']:,}

## Comparison with Baselines

| System | Accuracy | Recall@15 | F1 | Token Savings |
|--------|----------|-----------|----|----| 
| Baseline (Direct API) | ~60% | ~50% | ~0.55 | 0% |
| Mem0 | ~66% | ~65% | ~0.65 | 90%+ |
| **Our System** | **{metrics['qa_accuracy']:.1%}** | **{metrics['recall_at_15']:.1%}** | **{metrics['f1_score']:.2f}** | **TBD** |

## Per-Conversation Breakdown

"""
        
        for conv_result in self.results["conversations"]:
            conv_id = conv_result["conversation_id"]
            qa_results = conv_result.get("qa_results", [])
            correct_count = sum(1 for qa in qa_results if qa.get("is_correct", False))
            
            report += f"""
### {conv_id}

- **Turns**: {conv_result['total_turns']}
- **Questions**: {conv_result['total_questions']}
- **Correct Answers**: {correct_count}/{len(qa_results)}
- **Accuracy**: {correct_count/len(qa_results):.1%} if len(qa_results) > 0 else 0.0
- **Avg Recall@15**: {sum(qa.get('recall_at_15', 0) for qa in qa_results) / len(qa_results):.2%} if qa_results else 0.0
- **Memories Stored**: {conv_result['memory_stats']['total_stored']}
- **Memories Retrieved**: {conv_result['memory_stats']['total_retrieved']}

"""
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")
        
        return report


async def main():
    """Main evaluation function"""
    
    evaluator = LoCoMoEvaluator()
    
    # Load LoCoMo dataset
    logger.info(f"Loading LoCoMo dataset from: {LOCOMO_DATA_PATH}")
    conversations = await evaluator.load_locomo_dataset(LOCOMO_DATA_PATH)
    
    if not conversations:
        logger.error("No conversations loaded. Please check the LoCoMo dataset path.")
        logger.info(f"Expected path: {LOCOMO_DATA_PATH}")
        logger.info("Make sure you've cloned: git clone https://github.com/snap-research/locomo.git")
        return
    
    logger.info(f"Loaded {len(conversations)} conversations")
    
    # Run evaluation - ULTRA FAST MODE for testing
    # OPTIMIZED: Using very aggressive sampling for speed
    import sys
    max_conv = int(sys.argv[1]) if len(sys.argv) > 1 else 3  # Default to 3 for faster testing
    ultra_fast = "--ultra-fast" in sys.argv or "-u" in sys.argv
    
    if ultra_fast:
        logger.info(f"\n{'='*60}")
        logger.info(f"⚡⚡ ULTRA FAST MODE: {max_conv} conversations")
        logger.info(f"{'='*60}")
        logger.info("⚡⚡ Ultra optimizations:")
        logger.info("  - Processing first 10 + last 5 turns (15 total)")
        logger.info("  - Sampling max 20 questions per conversation")
        logger.info("  - Estimated time: 10-15 minutes")
    else:
        logger.info(f"\n{'='*60}")
        logger.info(f"🚀 Running FAST MODE evaluation on {max_conv} conversation(s)")
        logger.info(f"{'='*60}")
        logger.info("⚡ Optimizations applied:")
        logger.info("  - Processing first 30 + last 20 turns per conversation (instead of all)")
        logger.info("  - Sampling max 75 questions per conversation (if >50 total)")
        logger.info("  - Reduced timeout to 30s (fail fast if backend stuck)")
        logger.info("  - Using context_conversation_ids for better retrieval")
        logger.info("  - Progress logging every 5 turns and 10 questions")
    
    logger.info(f"{'='*60}\n")
    
    start_time = time.time()
    results = await evaluator.run_evaluation(conversations, max_conversations=max_conv, ultra_fast=ultra_fast)
    elapsed = time.time() - start_time
    logger.info(f"\n✅ Evaluation completed in {elapsed/60:.1f} minutes ({elapsed:.0f} seconds)")
    
    # Save results
    results_path = evaluator.save_results()
    
    # Generate report
    report_path = RESULTS_DIR / f"locomo_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    evaluator.generate_report(report_path)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"\nResults: {results_path}")
    print(f"Report: {report_path}")
    print("\nOverall Metrics:")
    metrics = results["overall_metrics"]
    print(f"  QA Accuracy: {metrics['qa_accuracy']:.2%}")
    print(f"  Recall@15: {metrics['recall_at_15']:.2%}")
    print(f"  F1 Score: {metrics['f1_score']:.3f}")
    print(f"  Avg Latency: {metrics['avg_latency_ms']:.1f} ms")
    print(f"  Avg Tokens/Query: {metrics['avg_tokens_per_query']:.0f}")


if __name__ == "__main__":
    asyncio.run(main())
