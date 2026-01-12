"""Memory storage and retrieval endpoints"""
from fastapi import APIRouter, HTTPException, Depends, Query
import logging
from typing import Optional

from app.database.models import (
    MemoryStoreRequest, MemoryStoreResponse,
    MemoryDocument, MemoryListResponse,
    DecisionType
)
from app.database.mongo import get_db, MongoDB
from app.agents.thinker import ThinkerAgent
from app.agents.curator import CuratorAgent
from app.agents.negotiation import Negotiator, NegotiationStrategy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/memory", tags=["memory"])


@router.post("/store", response_model=MemoryStoreResponse)
async def store_memory(
    request: MemoryStoreRequest,
    db: MongoDB = Depends(get_db)
):
    """Store a memory in the database
    
    This endpoint automatically evaluates the memory using both agents
    and makes a negotiated decision before storing.
    
    Args:
        request: MemoryStoreRequest with conversation_id, turn_id, text, metadata
        db: Database dependency
    
    Returns:
        MemoryStoreResponse with status and memory_id
    """
    try:
        # Check for duplicate text
        existing_memory = await db.find_duplicate_memory(
            text=request.text,
            conversation_id=request.conversation_id
        )
        
        if existing_memory:
            logger.info(
                f"Duplicate memory detected: {existing_memory.get('memory_id')}, "
                f"skipping storage"
            )
            return MemoryStoreResponse(
                status="duplicate",
                memory_id=existing_memory.get('memory_id', ''),
                is_duplicate=True,
                message="This memory already exists in the database"
            )
        
        # Detect if this is a question (questions shouldn't be stored, only facts/answers)
        import re
        question_patterns = [
            r'^(what|who|where|when|why|how|which|whose|whom)\s+',  # Question words at start
            r'\?$',  # Ends with question mark
            r'^(is|are|was|were|do|does|did|can|could|will|would|should|may|might)\s+',  # Question verbs
            r'^(tell me|can you|could you|would you|please tell|what is|what are|who is|who are)',  # Question phrases
        ]
        
        # Check if message contains a question
        original_text = request.text
        text_lower = original_text.strip().lower()
        has_question = any(re.search(pattern, text_lower) for pattern in question_patterns)
        
        # Extract factual content from messages that contain both facts and questions
        # Example: "I'm building a React app. What's the best way?" -> Extract "I'm building a React app"
        factual_text = original_text
        extracted_factual = False
        
        if has_question:
            # Try to extract factual statements before the question
            # Look for sentence boundaries before question markers
            sentences = re.split(r'[.!?]\s+', original_text)
            
            factual_sentences = []
            question_sentences = []
            
            for sentence in sentences:
                sentence_lower = sentence.strip().lower()
                is_q = any(re.search(pattern, sentence_lower) for pattern in question_patterns)
                
                if is_q:
                    question_sentences.append(sentence)
                else:
                    factual_sentences.append(sentence)
            
            # If we have factual sentences, use those
            if factual_sentences:
                factual_text = '. '.join(factual_sentences).strip()
                if factual_text and len(factual_text) > 10:
                    extracted_factual = True
                    logger.info(f"Extracted factual content from mixed message: '{factual_text[:100]}...'")
        
        # Check if message is ONLY a question (no factual content)
        is_only_question = has_question and not extracted_factual
        
        # Evaluate with both agents - use factual text if extracted
        thinker = ThinkerAgent()
        curator = CuratorAgent()
        negotiator = Negotiator()
        
        # Evaluate the factual part (or full text if no question or no extraction)
        text_to_evaluate = factual_text if extracted_factual else original_text
        thinker_score, thinker_conf, thinker_explain = thinker.evaluate(text_to_evaluate)
        curator_score, curator_conf, curator_explain = curator.evaluate(text_to_evaluate)
        
        # Penalize ONLY if it's purely a question with no factual content
        if is_only_question:
            # Pure questions should not be stored (they're queries, not information)
            # Apply significant penalty to both scores
            thinker_score = thinker_score * 0.3  # Reduce by 70%
            curator_score = curator_score * 0.3   # Reduce by 70%
            logger.info(f"Pure question detected, applying penalty: '{original_text[:50]}...'")
        elif extracted_factual:
            # Message contains both facts and question - store the factual part
            # Don't penalize much since we're storing the factual content
            # Maybe slight reduction since it's partial information
            thinker_score = thinker_score * 0.9  # Small reduction (10%)
            curator_score = curator_score * 0.9
            logger.info(f"Question with factual content detected, storing facts only: '{factual_text[:50]}...'")
            # Update the text to store only the factual part
            request.text = factual_text
        
        # Negotiate decision
        final_score, decision, rationale = negotiator.negotiate(
            thinker_score=thinker_score,
            thinker_confidence=thinker_conf,
            thinker_explain=thinker_explain,
            curator_score=curator_score,
            curator_confidence=curator_conf,
            curator_explain=curator_explain,
            strategy=NegotiationStrategy.WEIGHTED
        )
        
        # Only store if decision is STORE (not DISCARD or SUMMARIZE)
        # DISCARD means not important enough, SUMMARIZE means store summary later
        if decision == DecisionType.DISCARD:
            logger.info(
                f"Memory discarded: decision={decision.value}, "
                f"thinker_score={thinker_score:.2f}, curator_score={curator_score:.2f}, "
                f"final_score={final_score:.2f}, rationale={rationale}"
            )
            return MemoryStoreResponse(
                status="discarded",
                memory_id="",
                is_duplicate=False,
                message=f"Memory discarded: {rationale}"
            )
        
        # FEATURE 1: Memory Consolidation (Mem0-style UPDATE)
        # Find similar memories and merge instead of creating duplicates
        similar_memories = await db.find_similar_memories(
            text=request.text,
            conversation_id=request.conversation_id,
            similarity_threshold=0.7,  # 70% similarity threshold
            limit=3
        )
        
        if similar_memories:
            # Found similar memory - UPDATE instead of ADD
            most_similar = similar_memories[0]
            similarity_score = most_similar.get('similarity_score', 0)
            
            logger.info(
                f"Similar memory found (similarity: {similarity_score:.2f}): {most_similar.get('memory_id')}"
            )
            
            # Merge texts: combine both, keeping unique information
            existing_text = most_similar.get('text', '')
            merged_text = f"{existing_text}. {request.text}" if existing_text != request.text else existing_text
            
            # Use higher scores (keep the best evaluation)
            merged_scores = {
                "thinker_score": max(thinker_score, most_similar.get('thinker_score', 0)),
                "curator_score": max(curator_score, most_similar.get('curator_score', 0)),
                "final_score": max(final_score, most_similar.get('final_score', 0))
            }
            
            # Update existing memory
            updated = await db.update_memory(
                memory_id=most_similar.get('memory_id'),
                new_text=merged_text,
                new_scores=merged_scores
            )
            
            if updated:
                logger.info(f"Memory consolidated (UPDATE): {most_similar.get('memory_id')}")
                return MemoryStoreResponse(
                    status="updated",
                    memory_id=most_similar.get('memory_id'),
                    is_duplicate=False,
                    message=f"Memory updated (consolidated with similar memory, similarity: {similarity_score:.2f})"
                )
        
        # FEATURE 2: Contradiction Detection
        # Check for contradictory memories (e.g., "I'm 25" vs "I'm 26")
        contradictions_found = []
        try:
            from app.services.llm_service import get_llm_service
            llm_service = get_llm_service(provider="ollama", model="llama3.2")
            
            # Get recent memories from same conversation
            recent_memories, _ = await db.get_memories(
                page=1,
                page_size=10,
                conversation_id=request.conversation_id,
                decision=DecisionType.STORE
            )
            
            for mem in recent_memories[:5]:  # Check top 5 recent
                mem_text = mem.get('text', '')
                if not mem_text:
                    continue
                
                # Use LLM to check for contradiction
                contradiction_prompt = (
                    f"Are these two statements contradictory (one contradicts the other)?\n\n"
                    f"Statement 1: {mem_text}\n"
                    f"Statement 2: {request.text}\n\n"
                    f"Answer only 'YES' if they contradict each other, 'NO' otherwise:"
                )
                
                try:
                    llm_response = llm_service.generate_response(contradiction_prompt, return_raw=False)
                    if isinstance(llm_response, tuple):
                        llm_response = llm_response[0]
                    
                    if "yes" in llm_response.lower()[:10]:
                        contradictions_found.append(mem)
                        logger.info(f"Contradiction detected: {mem.get('memory_id')} contradicts new memory")
                except Exception as e:
                    logger.warning(f"Contradiction check failed: {e}")
                    # Fallback: simple keyword-based contradiction detection
                    # Check for conflicting numbers, dates, or opposite statements
                    import re
                    numbers1 = set(re.findall(r'\b\d+\b', mem_text))
                    numbers2 = set(re.findall(r'\b\d+\b', request.text))
                    if numbers1 and numbers2 and numbers1 != numbers2:
                        # Different numbers might indicate contradiction
                        contradictions_found.append(mem)
            
            # DELETE contradictory memories
            for contradicted_mem in contradictions_found:
                await db.delete_memory(contradicted_mem.get('memory_id'))
                logger.info(f"Deleted contradictory memory: {contradicted_mem.get('memory_id')}")
        
        except Exception as e:
            logger.warning(f"Contradiction detection failed: {e}")
            # Continue with storage even if contradiction check fails
        
        # PROBLEM 2 FIX: Handle SUMMARIZE decision - replace original memories with summary
        if decision == DecisionType.SUMMARIZE:
            logger.info(f"SUMMARIZE decision made for: '{request.text[:100]}...'")
            
            # Generate summary of the current text and recent related memories
            try:
                from app.services.llm_service import get_llm_service
                llm_service = get_llm_service(provider="ollama", model="llama3.2")
                
                # Get recent memories from same conversation that should be summarized together
                recent_memories, _ = await db.get_memories(
                    page=1,
                    page_size=10,  # Get last 10 memories
                    conversation_id=request.conversation_id,
                    decision=DecisionType.STORE
                )
                
                # Filter out summary memories (those starting with [SUMMARY])
                recent_memories = [m for m in recent_memories if not m.get('text', '').startswith('[SUMMARY]')]
                
                # Collect texts to summarize: current text + recent related memories
                texts_to_summarize = [request.text]
                
                # Find semantically related memories (similar topic/context)
                related_memories = []
                for mem in recent_memories[:5]:  # Check top 5 recent
                    mem_text = mem.get('text', '')
                    if not mem_text:
                        continue
                    
                    # Simple similarity check: word overlap or semantic similarity
                    # For now, include memories from same conversation turn window
                    # (More sophisticated: use embeddings for semantic similarity)
                    words_current = set(request.text.lower().split())
                    words_mem = set(mem_text.lower().split())
                    overlap = len(words_current & words_mem) / max(len(words_current | words_mem), 1)
                    
                    # If >30% word overlap or same turn_id range, consider related
                    if overlap > 0.3 or abs(mem.get('turn_id', 0) - request.turn_id) <= 2:
                        related_memories.append(mem)
                        texts_to_summarize.append(mem_text)
                
                # Generate summary with improved prompt
                # Build a clear, structured prompt that forces extraction of key facts
                memories_text = "\n".join([f"{i+1}. {text}" for i, text in enumerate(texts_to_summarize)])
                
                summary_prompt = (
                    f"Extract the key facts from these conversation memories. Write ONLY factual statements, no explanations or meta-commentary.\n\n"
                    f"Rules:\n"
                    f"1. Extract concrete facts, decisions, preferences\n"
                    f"2. Remove questions - only keep statements\n"
                    f"3. Write as simple facts (e.g., 'User is building React app with TypeScript')\n"
                    f"4. Do NOT write 'I understand', 'The user said', 'You are asking', or similar phrases\n"
                    f"5. Do NOT include the prompt text or instructions\n"
                    f"6. Maximum 2 sentences\n\n"
                    f"Memories:\n{memories_text}\n\n"
                    f"Facts only:"
                )
                
                summary = llm_service.generate_response(summary_prompt, return_raw=False)
                if isinstance(summary, tuple):
                    summary = summary[0]
                
                summary = summary.strip()
                
                # Clean up common LLM artifacts
                # Remove common prefixes that LLMs add
                unwanted_prefixes = [
                    "I've received your",
                    "I understand you're asking about",
                    "I understand you're",
                    "You are asking about",
                    "You are a memory extraction",
                    "The user",
                    "The conversation",
                    "Based on the",
                    "Here's a summary",
                    "Summary:",
                    "Key facts:",
                    "Extracted facts:",
                    "The following",
                    "From the memories",
                    "The memories indicate"
                ]
                for prefix in unwanted_prefixes:
                    if summary.lower().startswith(prefix.lower()):
                        # Remove the prefix and any following punctuation/whitespace
                        summary = summary[len(prefix):].strip()
                        # Remove leading colon, dash, period, or quotes if present
                        summary = summary.lstrip(':').lstrip('-').lstrip('.').lstrip("'").lstrip('"').strip()
                        # Remove trailing quotes
                        summary = summary.rstrip("'").rstrip('"').strip()
                        break
                
                # Check if summary contains prompt fragments (like "You are a memory extraction")
                if "you are a memory" in summary.lower() or "memory extraction" in summary.lower():
                    logger.warning("Summary contains prompt fragments, using fallback")
                    summary = ""  # Force fallback
                
                # Validate summary quality and create fallback if needed
                import re
                original_length = sum(len(t.split()) for t in texts_to_summarize)
                summary_length = len(summary.split())
                
                # Helper function to create fallback summary
                def create_fallback_summary():
                    """Create a fallback summary by extracting factual content"""
                    first_memory = texts_to_summarize[0] if texts_to_summarize else request.text
                    
                    # Split by sentences first
                    sentences = re.split(r'[.!?]\s+', first_memory)
                    
                    # Find factual sentences (not questions)
                    factual_sentences = []
                    for sentence in sentences:
                        sentence_lower = sentence.strip().lower()
                        # Check if it's a question
                        is_question = (
                            sentence_lower.startswith(('what', 'who', 'where', 'when', 'why', 'how', 'which', 'can you', 'could you', 'should i', 'do you')) or
                            sentence.strip().endswith('?')
                        )
                        if not is_question and len(sentence.strip().split()) >= 3:
                            factual_sentences.append(sentence.strip())
                    
                    # If we have factual sentences, use them
                    if factual_sentences:
                        # Combine factual sentences, limit to 2 sentences max
                        summary = '. '.join(factual_sentences[:2])
                        # Convert to third person if it starts with "I'm" or "I am"
                        summary = re.sub(r'^I\'m\s+', 'User is ', summary, flags=re.IGNORECASE)
                        summary = re.sub(r'^I am\s+', 'User is ', summary, flags=re.IGNORECASE)
                        summary = re.sub(r'^I\s+', 'User ', summary, flags=re.IGNORECASE)
                        return summary.strip()
                    else:
                        # No factual sentences found, extract from the whole text
                        cleaned = re.sub(r'\?+', '', first_memory)
                        cleaned = re.sub(r'^(what|who|where|when|why|how|which|can you|could you)\s+', '', cleaned, flags=re.IGNORECASE)
                        # Convert first person to third person
                        cleaned = re.sub(r'^I\'m\s+', 'User is ', cleaned, flags=re.IGNORECASE)
                        cleaned = re.sub(r'^I am\s+', 'User is ', cleaned, flags=re.IGNORECASE)
                        cleaned = re.sub(r'^I\s+', 'User ', cleaned, flags=re.IGNORECASE)
                        # Take first 20 words
                        words = cleaned.split()
                        return ' '.join(words[:20]) if len(words) >= 20 else cleaned.strip()
                
                # Check if summary is too short, too generic, or contains prompt fragments
                generic_prefixes = ('i\'ve', 'i have', 'i understand', 'the user', 'the conversation', 'based on', 'here\'s', 'you are')
                contains_prompt_fragments = any(phrase in summary.lower() for phrase in ['memory extraction', 'you are a', 'asking about'])
                
                if summary_length < 5 or summary.lower().startswith(generic_prefixes) or contains_prompt_fragments or not summary:
                    logger.warning(f"Summary too short/generic/contains fragments ({summary_length} words), creating fallback")
                    summary = create_fallback_summary()
                    summary_length = len(summary.split())
                
                # Ensure summary is significantly shorter (at least 50% reduction) but meaningful
                if summary_length >= original_length * 0.8:
                    # Summary is too long, truncate intelligently at sentence boundary
                    summary_words = summary.split()
                    target_length = max(10, int(original_length * 0.5))  # At least 10 words, or 50% of original
                    truncated = ' '.join(summary_words[:target_length])
                    # Find last sentence end
                    last_period = truncated.rfind('.')
                    last_exclamation = truncated.rfind('!')
                    last_sentence_end = max(last_period, last_exclamation)
                    if last_sentence_end > target_length * 0.7:  # If we have a sentence end in reasonable range
                        summary = truncated[:last_sentence_end + 1]
                    else:
                        summary = truncated
                    summary_length = len(summary.split())
                    logger.warning(f"Summary was too long, truncated to {summary_length} words")
                
                # Final check: ensure we have a meaningful summary
                if summary_length < 5:
                    summary = create_fallback_summary()
                    logger.warning(f"Final fallback summary created: {summary[:50]}...")
                
                # Replace related memories with the summary
                replaced_count = 0
                if related_memories:
                    # Update the most recent related memory with the summary
                    most_recent = related_memories[0]
                    updated = await db.update_memory(
                        memory_id=most_recent.get('memory_id'),
                        new_text=f"[SUMMARY] {summary}",
                        new_scores={
                            "thinker_score": thinker_score,
                            "curator_score": curator_score,
                            "final_score": final_score
                        }
                    )
                    
                    if updated:
                        replaced_count = 1
                        logger.info(f"Replaced memory {most_recent.get('memory_id')} with summary")
                    
                    # Delete other related memories (they're now in the summary)
                    for mem in related_memories[1:]:
                        await db.delete_memory(mem.get('memory_id'))
                        replaced_count += 1
                        logger.info(f"Deleted memory {mem.get('memory_id')} (summarized)")
                
                # If no related memories found, create new summary memory
                if replaced_count == 0:
                    summary_memory = MemoryDocument(
                        conversation_id=request.conversation_id,
                        turn_id=request.turn_id,
                        text=f"[SUMMARY] {summary}",
                        thinker_score=thinker_score,
                        curator_score=curator_score,
                        final_score=final_score,
                        decision=DecisionType.STORE,  # Summary is stored
                        rationale=f"Summary: {rationale}",
                        metadata={
                            **(request.metadata or {}),
                            "is_summary": True,
                            "original_length": original_length,
                            "summarized_count": len(texts_to_summarize)
                        }
                    )
                    memory_id = await db.store_memory(summary_memory)
                    logger.info(f"Created new summary memory: {memory_id}")
                else:
                    memory_id = most_recent.get('memory_id')
                
                return MemoryStoreResponse(
                    status="summarized",
                    memory_id=memory_id,
                    is_duplicate=False,
                    message=f"Summarized and replaced {replaced_count} memories. Summary: {summary[:100]}...",
                    contradictions_removed=len(contradictions_found)
                )
                
            except Exception as e:
                logger.error(f"Failed to create summary: {e}")
                # Fallback: store as normal STORE decision if summarization fails
                logger.warning("Summary generation failed, storing as normal memory")
                decision = DecisionType.STORE  # Fallback to STORE
        
        # Create memory document (for STORE decisions, or fallback from SUMMARIZE)
        memory = MemoryDocument(
            conversation_id=request.conversation_id,
            turn_id=request.turn_id,
            text=request.text,
            thinker_score=thinker_score,
            curator_score=curator_score,
            final_score=final_score,
            decision=decision,
            rationale=rationale,
            metadata=request.metadata
        )
        
        # Store in database (only for STORE decisions now, SUMMARIZE handled above)
        memory_id = await db.store_memory(memory)
        
        # FEATURE 3: Auto-create rolling summaries for long conversations
        # Create summary every 15-20 memories
        try:
            total_memories, _ = await db.get_memories(
                page=1,
                page_size=1000,
                conversation_id=request.conversation_id,
                decision=DecisionType.STORE
            )
            
            # Check if we should create a summary (every 15 memories)
            if len(total_memories) > 0 and len(total_memories) % 15 == 0:
                logger.info(f"Creating rolling summary for conversation {request.conversation_id} ({len(total_memories)} memories)")
                try:
                    from app.routers.summaries import create_summary
                    from app.routers.summaries import SummaryRequest
                    
                    summary_request = SummaryRequest(
                        conversation_id=request.conversation_id,
                        max_memories=20
                    )
                    await create_summary(summary_request, db)
                    logger.info(f"Rolling summary created for conversation {request.conversation_id}")
                except Exception as e:
                    logger.warning(f"Failed to create rolling summary: {e}")
        except Exception as e:
            logger.warning(f"Failed to check for summary creation: {e}")
        
        logger.info(
            f"Memory stored: {memory_id}, decision={decision.value}, "
            f"score={final_score:.2f}"
        )
        
        return MemoryStoreResponse(
            status="ok",
            memory_id=memory_id,
            is_duplicate=False,
            message=f"Memory {decision.value}d: {rationale}",
            contradictions_removed=len(contradictions_found)
        )
        
    except Exception as e:
        logger.error(f"Failed to store memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/all", response_model=MemoryListResponse)
async def get_all_memories(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=100, description="Items per page"),
    conversation_id: Optional[str] = Query(None, description="Filter by conversation ID"),
    decision: Optional[DecisionType] = Query(None, description="Filter by decision type"),
    db: MongoDB = Depends(get_db)
):
    """Get all stored memories with pagination and filtering
    
    Args:
        page: Page number (1-indexed)
        page_size: Number of items per page
        conversation_id: Optional filter by conversation ID
        decision: Optional filter by decision type
        db: Database dependency
    
    Returns:
        MemoryListResponse with list of memories and pagination info
    """
    try:
        memories, total = await db.get_memories(
            page=page,
            page_size=page_size,
            conversation_id=conversation_id,
            decision=decision
        )
        
        logger.info(f"Retrieved {len(memories)} memories (page {page}/{(total + page_size - 1) // page_size})")
        
        return MemoryListResponse(
            memories=[MemoryDocument(**m) for m in memories],
            total=total,
            page=page,
            page_size=page_size
        )
        
    except Exception as e:
        logger.error(f"Failed to get memories: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{memory_id}")
async def get_memory(
    memory_id: str,
    db: MongoDB = Depends(get_db)
):
    """Get a specific memory by ID
    
    Args:
        memory_id: Memory ID
        db: Database dependency
    
    Returns:
        Memory document
    """
    try:
        memory = await db.get_memory_by_id(memory_id)
        
        if not memory:
            raise HTTPException(status_code=404, detail="Memory not found")
        
        return memory
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    db: MongoDB = Depends(get_db)
):
    """Delete a memory by ID
    
    Args:
        memory_id: Memory ID to delete
        db: Database dependency
    
    Returns:
        Success status
    """
    try:
        deleted = await db.delete_memory(memory_id)
        
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        
        logger.info(f"Memory deleted: {memory_id}")
        
        return {
            "status": "ok",
            "message": "Memory deleted successfully",
            "memory_id": memory_id
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats/summary")
async def get_memory_stats(db: MongoDB = Depends(get_db)):
    """Get summary statistics of stored memories
    
    Returns:
        Statistics about stored memories
    """
    try:
        # Get total counts
        total_memories = await db.db.memories.count_documents({})
        stored_count = await db.db.memories.count_documents({"decision": "store"})
        summarized_count = await db.db.memories.count_documents({"decision": "summarize"})
        discarded_count = await db.db.memories.count_documents({"decision": "discard"})
        
        # Get unique conversations
        unique_convs = await db.db.memories.distinct("conversation_id")
        
        stats = {
            "total_memories": total_memories,
            "stored": stored_count,
            "summarized": summarized_count,
            "discarded": discarded_count,
            "unique_conversations": len(unique_convs),
            "decisions": {
                "store_rate": stored_count / total_memories if total_memories > 0 else 0,
                "summarize_rate": summarized_count / total_memories if total_memories > 0 else 0,
                "discard_rate": discarded_count / total_memories if total_memories > 0 else 0
            }
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
