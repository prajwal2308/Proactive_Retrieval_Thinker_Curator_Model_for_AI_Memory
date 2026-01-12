"""Proactive Retrieval Endpoint - Retrieve relevant memories based on current context"""
from fastapi import APIRouter, HTTPException, Depends, Query
import logging
import re
from typing import List, Optional
from pydantic import BaseModel

from app.database.models import MemoryDocument
from app.database.mongo import get_db, MongoDB
from app.agents.thinker import ThinkerAgent
from app.agents.curator import CuratorAgent
from app.agents.negotiation import Negotiator, NegotiationStrategy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/proactive", tags=["proactive-retrieval"])


class ProactiveRetrievalRequest(BaseModel):
    """Request for proactive memory retrieval"""
    context: str  # Current conversation context
    conversation_id: Optional[str] = None  # Optional: filter to same conversation
    top_k: int = 5  # Number of memories to retrieve
    min_score: float = 0.3  # Minimum relevance score threshold (lowered for better recall)


class RetrievedMemory(BaseModel):
    """A retrieved memory with relevance score"""
    memory: MemoryDocument
    relevance_score: float
    thinker_relevance: float
    curator_relevance: float
    explanation: str


class ProactiveRetrievalResponse(BaseModel):
    """Response with proactively retrieved memories"""
    memories: List[RetrievedMemory]
    context: str
    total_available: int
    retrieved_count: int


@router.post("/retrieve", response_model=ProactiveRetrievalResponse)
async def proactive_retrieve(
    request: ProactiveRetrievalRequest,
    db: MongoDB = Depends(get_db)
):
    """Proactively retrieve relevant memories based on current context
    
    This is the KEY feature of proactive retrieval - it retrieves memories
    BEFORE they're explicitly requested, based on semantic and practical relevance.
    
    Args:
        request: ProactiveRetrievalRequest with context, filters, and parameters
        db: Database dependency
    
    Returns:
        ProactiveRetrievalResponse with ranked list of relevant memories
    """
    try:
        # Get all stored memories (or filter by conversation_id)
        query = {}
        if request.conversation_id:
            query['conversation_id'] = request.conversation_id
        
        # Get only STORE memories (not DISCARD) - these are the ones worth retrieving
        from app.database.models import DecisionType
        
        # FEATURE 3: Prefer summaries for long conversations (Mem0-style)
        # Check if summary exists - if so, include it in retrieval
        summary_memories = []
        if request.conversation_id:
            try:
                all_memories, _ = await db.get_memories(
                    page=1,
                    page_size=1000,
                    conversation_id=request.conversation_id,
                    decision=DecisionType.STORE
                )
                # Find summary memories (marked with [SUMMARY])
                for mem in all_memories:
                    if mem.get('text', '').startswith('[SUMMARY]'):
                        summary_memories.append(mem)
            except Exception as e:
                logger.warning(f"Failed to check for summaries: {e}")
        
        # Get memories - include both STORE and SUMMARIZE decisions
        # SUMMARIZE memories are also stored and should be retrievable
        memories, total = await db.get_memories(
            page=1,
            page_size=1000,  # Get all for ranking
            conversation_id=request.conversation_id,
            decision=None  # Get all stored memories (STORE and SUMMARIZE), filter out DISCARD manually
        )
        
        # Filter out DISCARD memories manually (they shouldn't be retrieved)
        memories = [m for m in memories if m.get('decision') != 'discard' and m.get('decision') != DecisionType.DISCARD]
        
        # If summary exists and we have many memories, prioritize summary
        if summary_memories and len(memories) > 10:
            # Add summary to memories list for retrieval (it will be scored like other memories)
            memories.extend(summary_memories)
        
        if not memories:
            logger.info("No memories found for proactive retrieval")
            return ProactiveRetrievalResponse(
                memories=[],
                context=request.context,
                total_available=0,
                retrieved_count=0
            )
        
        # Initialize agents for relevance scoring
        thinker = ThinkerAgent()
        curator = CuratorAgent()
        negotiator = Negotiator()
        
        # Score each memory against the current context
        scored_memories = []
        
        for mem_dict in memories:
            memory = None  # Initialize to avoid UnboundLocalError
            try:
                # Handle missing fields that might not be in older memories
                mem_dict_copy = mem_dict.copy()
                # Set defaults for required fields if missing
                if 'turn_id' not in mem_dict_copy:
                    mem_dict_copy['turn_id'] = 0
                if 'final_score' not in mem_dict_copy:
                    mem_dict_copy['final_score'] = (mem_dict_copy.get('thinker_score', 0) + mem_dict_copy.get('curator_score', 0)) / 2
                if 'rationale' not in mem_dict_copy:
                    mem_dict_copy['rationale'] = ''
                # Use the imported MemoryDocument (already imported at top of file)
                memory = MemoryDocument(**mem_dict_copy)
                
                # Evaluate relevance using both agents
                # We compare the stored memory text with the current context
                # by evaluating how relevant the memory is to the context
                
                # Method 1: Evaluate the memory text itself (what was stored)
                # Method 2: Evaluate similarity between context and memory
                # We'll use Method 1 for now (can be enhanced with embeddings later)
                
                # Evaluate relevance by comparing context with memory
                # Strategy: Create a combined text that includes both context and memory
                # This helps the models understand the relationship
                
                # Method: Evaluate how well the memory relates to the context
                # by creating a combined evaluation
                
                # Improved relevance calculation with word overlap + combined evaluation
                
                # Method 1: Word overlap using statistical methods (domain-agnostic)
                from app.utils.text_analysis import (
                    calculate_word_similarity, 
                    calculate_phrase_similarity,
                    identify_key_terms
                )
                
                # Use statistical methods to extract important words (not hardcoded lists)
                jaccard, context_coverage, memory_coverage, overlap = calculate_word_similarity(
                    request.context, 
                    memory.text
                )
                
                # Calculate phrase overlap (bigrams)
                phrase_overlap = calculate_phrase_similarity(request.context, memory.text, n=2)
                
                # Phrase overlap bonus (multi-word phrases like "machine learning", "connection string")
                phrase_bonus = min(phrase_overlap * 0.2, 0.3)  # Up to 30% bonus for phrase matches
                
                # Combined word similarity: weighted towards coverage
                word_similarity = (
                    jaccard * 0.25 +          # Overall similarity
                    context_coverage * 0.5 +  # How well memory covers context (most important)
                    memory_coverage * 0.15 +  # How well context covers memory
                    phrase_bonus              # Bonus for phrase matches
                )
                
                # Boost for exact keyword matches (if key terms from context appear in memory)
                if overlap > 0:
                    # If there's any overlap, give a minimum boost
                    word_similarity = max(word_similarity, 0.3)  # Minimum 30% if any overlap
                
                # Identify key terms in both texts using TF-based scoring (statistical, not hardcoded)
                context_key_terms = {term for term, _ in identify_key_terms(request.context, top_k=10)}
                memory_key_terms = {term for term, _ in identify_key_terms(memory.text, top_k=10)}
                key_term_overlap = len(context_key_terms & memory_key_terms)
                
                if key_term_overlap > 0:
                    # Boost for key term matches (statistically important terms, not hardcoded)
                    # Key terms are identified by frequency and length, not by domain knowledge
                    key_term_boost = min(key_term_overlap * 0.12, 0.35)  # Up to 35% boost
                    word_similarity = min(1.0, word_similarity + key_term_boost)
                    logger.debug(f"Key term boost: {key_term_overlap} terms matched, added {key_term_boost:.2%} boost")
                
                # Additional boost for exact technical term matches (e.g., "mongodb", "react", "typescript")
                # Extract all words from context and memory (lowercase, alphanumeric)
                context_words = set(re.findall(r'\b[a-z0-9]{3,}\b', request.context.lower()))
                memory_words = set(re.findall(r'\b[a-z0-9]{3,}\b', memory.text.lower()))
                exact_word_matches = context_words & memory_words
                
                # Filter out common stop words
                common_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use'}
                exact_word_matches = exact_word_matches - common_words
                
                if exact_word_matches:
                    # Boost for exact technical term matches (especially important for problem queries)
                    # Longer words (technical terms) get higher boost
                    technical_boost = sum(0.08 * len(word) for word in exact_word_matches if len(word) >= 4) / max(len(exact_word_matches), 1)
                    technical_boost = min(technical_boost, 0.4)  # Cap at 40% boost
                    word_similarity = min(1.0, word_similarity + technical_boost)
                    logger.debug(f"Technical term boost: {exact_word_matches} matched, added {technical_boost:.2%} boost")
                
                # Heavy penalty for completely unrelated (no overlap at all)
                # BUT: For personal queries, be more lenient - semantic understanding matters more
                if overlap == 0 and phrase_overlap == 0:
                    # Check if it's a personal query - if so, don't penalize as heavily
                    # Personal queries might not have keyword overlap but still be relevant
                    if not is_personal_query:
                        word_similarity = word_similarity * 0.2  # Very heavy penalty (80% reduction) for no overlap
                    else:
                        word_similarity = word_similarity * 0.5  # Less penalty for personal queries (50% reduction)
                
                # Detect query types using pattern matching (domain-agnostic)
                # Personal queries: user asking about themselves/their context
                context_lower = request.context.lower()
                is_personal_query = (
                    any(phrase in context_lower for phrase in [
                        'what is my', 'what am', 'who am', 'tell me about', 
                        'what did we', 'what did i', 'remember', 'what do you know',
                        'which', 'my', 'i am', 'i\'m'
                    ]) or
                    context_lower.startswith(('what is', 'what are', 'who is', 'where is'))
                )
                
                # Problem/issue queries: user asking about problems
                is_problem_query = any(phrase in context_lower for phrase in [
                    'what is issue', 'what is the issue', 'what is problem', 
                    'what is the problem', 'what is wrong', 'issue with', 
                    'problem with', 'not working', 'broken', 'error', 'failed', 'failure'
                ])
                
                # Check if memory contains user's context (first person, possessive, or specific details)
                memory_lower = memory.text.lower()
                memory_has_personal_info = (
                    any(phrase in memory_lower for phrase in [
                        'i am', 'i\'m', 'my', 'user is', 'user\'s'
                    ]) or
                    # Check for specific details (proper nouns, technical terms, etc.)
                    len([w for w in memory_lower.split() if len(w) > 5 and w[0].isupper()]) > 0
                )
                
                # Check if memory contains problem-related content
                memory_has_problem_info = any(phrase in memory_lower for phrase in [
                    'error', 'issue', 'problem', 'not working', 'broken', 'failed', 
                    'failure', 'wrong', 'fix', 'solution'
                ])
                
                # Method 2: Combined text evaluation (how well they relate when evaluated together)
                # Use a more natural format for better semantic understanding
                if is_personal_query:
                    # For personal queries, frame it as "Can this information help answer the user's question about themselves?"
                    combined_text = f"User asks about themselves: {request.context}\n\nI have this information about the user: {memory.text}\n\nIs this information relevant and useful for answering the user's question?"
                else:
                    combined_text = f"User asks: {request.context}\n\nAvailable information: {memory.text}\n\nIs this information relevant to answering the user's question?"
                
                combined_thinker_score, combined_thinker_conf, combined_thinker_exp = thinker.evaluate(combined_text)
                combined_curator_score, combined_curator_conf, combined_curator_exp = curator.evaluate(combined_text)
                
                # Boost for personal information queries (user asking about themselves)
                if is_personal_query and memory_has_personal_info:
                    # Significant boost for personal queries matching personal memories
                    combined_thinker_score = min(combined_thinker_score + 0.3, 1.0)
                    combined_curator_score = min(combined_curator_score + 0.3, 1.0)
                    logger.info(f"Personal query boost applied: query='{request.context[:50]}...', memory='{memory.text[:50]}...'")
                
                # Method 3: Individual evaluations for score similarity
                memory_thinker_score, _, _ = thinker.evaluate(memory.text)
                memory_curator_score, _, _ = curator.evaluate(memory.text)
                context_thinker_score, _, _ = thinker.evaluate(request.context)
                context_curator_score, _, _ = curator.evaluate(request.context)
                
                # Score similarity (if both score similarly, they might be related)
                thinker_similarity = 1.0 - abs(context_thinker_score - memory_thinker_score)
                curator_similarity = 1.0 - abs(context_curator_score - memory_curator_score)
                
                # Combine all factors for relevance with improved weighting for real-world scenarios:
                # For personal queries, semantic understanding is more important than keyword matching
                # 1. Combined evaluation (40-50%) - semantic understanding (MOST IMPORTANT for personal queries)
                # 2. Word overlap (30-40%) - keyword matching (important but not everything)
                # 3. Score similarity (10%) - similar importance scores
                # 4. Original importance (10%) - stored importance (more weight for high-quality memories)
                
                # IMPORTANT: If query matches BOTH personal AND problem patterns, prioritize problem query
                # (e.g., "what is my issue with mongodb?" should prioritize MongoDB memories over personal info)
                # Problem queries are more specific and actionable than general personal queries
                
                # Special handling for problem queries (user asking about specific issues/problems)
                # Check this FIRST if both patterns match, because problem queries are more specific
                if is_problem_query and memory_has_problem_info:
                    # For problem/issue queries, prioritize word overlap (problems often share keywords)
                    combined_thinker = (
                        combined_thinker_score * 0.45 +             # Combined evaluation (semantic)
                        word_similarity * 0.35 +                   # Word overlap (higher weight for problem keywords)
                        thinker_similarity * 0.1 +                 # Score similarity
                        memory.thinker_score * 0.1                 # Original importance
                    )
                    combined_curator = (
                        combined_curator_score * 0.45 +             # Combined evaluation (semantic)
                        word_similarity * 0.35 +                   # Word overlap (higher weight for problem keywords)
                        curator_similarity * 0.1 +                 # Score similarity
                        memory.curator_score * 0.1                 # Original importance
                    )
                # Special handling for personal queries (user asking about themselves)
                # Only apply if NOT a problem query (to avoid conflicts)
                elif is_personal_query and memory_has_personal_info and not is_problem_query:
                    # For personal queries, prioritize semantic understanding over keyword matching
                    combined_thinker = (
                        combined_thinker_score * 0.5 +             # Combined evaluation (semantic) - PRIMARY for personal
                        word_similarity * 0.3 +                    # Word overlap (still important)
                        thinker_similarity * 0.1 +                 # Score similarity
                        memory.thinker_score * 0.1                 # Original importance
                    )
                    combined_curator = (
                        combined_curator_score * 0.5 +              # Combined evaluation (semantic) - PRIMARY
                        word_similarity * 0.3 +                    # Word overlap
                        curator_similarity * 0.1 +                 # Score similarity
                        memory.curator_score * 0.1                 # Original importance
                    )
                elif word_similarity < 0.1:
                    # Very low keyword overlap - but still check semantic relevance
                    # Don't penalize too heavily - semantic understanding might still find relevance
                    combined_thinker = (
                        combined_thinker_score * 0.6 +              # Combined evaluation (semantic) - MORE IMPORTANT
                        word_similarity * 0.2 +                    # Word overlap (reduced weight)
                        thinker_similarity * 0.1 +                 # Score similarity
                        memory.thinker_score * 0.1                 # Original importance
                    )
                    combined_curator = (
                        combined_curator_score * 0.6 +             # Combined evaluation (semantic)
                        word_similarity * 0.2 +                    # Word overlap
                        curator_similarity * 0.1 +                 # Score similarity
                        memory.curator_score * 0.1                 # Original importance
                    )
                else:
                    # Normal combination - balanced approach
                    combined_thinker = (
                        word_similarity * 0.4 +                    # Word overlap (keyword matching)
                        combined_thinker_score * 0.4 +              # Combined evaluation (semantic)
                        thinker_similarity * 0.1 +                 # Score similarity
                        memory.thinker_score * 0.1                 # Original importance
                    )
                    combined_curator = (
                        word_similarity * 0.4 +                    # Word overlap (keyword matching)
                        combined_curator_score * 0.4 +             # Combined evaluation (semantic)
                        curator_similarity * 0.1 +                 # Score similarity
                        memory.curator_score * 0.1                 # Original importance
                    )
                
                thinker_conf = combined_thinker_conf
                curator_conf = combined_curator_conf
                thinker_exp = f"Overlap: {overlap} words, {phrase_overlap} phrases (similarity: {word_similarity:.1%}, coverage: {context_coverage:.1%}), Combined: {combined_thinker_exp[:30]}..."
                curator_exp = f"Overlap: {overlap} words, {phrase_overlap} phrases (similarity: {word_similarity:.1%}, coverage: {context_coverage:.1%}), Combined: {combined_curator_exp[:30]}..."
                
                # Negotiate final relevance score
                relevance_score, _, _ = negotiator.negotiate(
                    thinker_score=combined_thinker,
                    thinker_confidence=thinker_conf,
                    thinker_explain=thinker_exp,
                    curator_score=combined_curator,
                    curator_confidence=curator_conf,
                    curator_explain=curator_exp,
                    strategy=NegotiationStrategy.WEIGHTED
                )
                
                # Only include if above threshold
                if relevance_score >= request.min_score:
                    scored_memories.append({
                        'memory': memory,
                        'relevance_score': relevance_score,
                        'thinker_relevance': combined_thinker,
                        'curator_relevance': combined_curator,
                        'explanation': f"Relevant to context: {thinker_exp[:100]}..."
                    })
                    
            except Exception as e:
                # Get memory_id safely without accessing memory object if it failed to create
                memory_id = 'unknown'
                try:
                    if isinstance(mem_dict, dict):
                        memory_id = mem_dict.get('memory_id', 'unknown')
                    if memory and hasattr(memory, 'memory_id'):
                        memory_id = memory.memory_id
                except:
                    pass
                logger.warning(f"Failed to score memory {memory_id}: {type(e).__name__}: {str(e)[:200]}")
                continue
        
        # Sort by relevance score (descending)
        scored_memories.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        # Special handling for personal queries: if no memories found but it's a personal query,
        # retrieve recent memories from the same conversation (fallback for real-world scenarios)
        context_lower = request.context.lower()
        is_personal_query = (
            any(phrase in context_lower for phrase in [
                'what is my', 'what am', 'who am', 'tell me about', 
                'what did we', 'what did i', 'remember', 'what do you know',
                'which', 'my', 'i am', 'i\'m'
            ]) or
            context_lower.startswith(('what is', 'what are', 'who is', 'where is'))
        )
        
        if len(scored_memories) == 0 and is_personal_query and request.conversation_id:
            # Fallback: Get recent STORE memories from same conversation for personal queries
            logger.info(f"No memories found via relevance scoring for personal query, falling back to conversation history")
            try:
                fallback_memories, _ = await db.get_memories(
                    page=1,
                    page_size=request.top_k,
                    conversation_id=request.conversation_id,
                    decision=DecisionType.STORE
                )
                
                # Add fallback memories with moderate relevance scores
                # Use the MemoryDocument imported at module level (line 8)
                for mem_dict in fallback_memories:
                    # Handle missing fields for fallback memories too
                    mem_dict_copy = mem_dict.copy()
                    if 'turn_id' not in mem_dict_copy:
                        mem_dict_copy['turn_id'] = 0
                    if 'final_score' not in mem_dict_copy:
                        mem_dict_copy['final_score'] = (mem_dict_copy.get('thinker_score', 0) + mem_dict_copy.get('curator_score', 0)) / 2
                    if 'rationale' not in mem_dict_copy:
                        mem_dict_copy['rationale'] = ''
                    memory_doc = MemoryDocument(**mem_dict_copy)
                    scored_memories.append({
                        'memory': memory_doc,
                        'relevance_score': 0.6,  # Moderate score for fallback
                        'thinker_relevance': 0.6,
                        'curator_relevance': 0.6,
                        'explanation': "Retrieved from conversation history for personal query"
                    })
                logger.info(f"Added {len(fallback_memories)} fallback memories from conversation history")
            except Exception as e:
                logger.warning(f"Fallback retrieval failed: {e}")
        
        # Take top-k
        top_memories = scored_memories[:request.top_k]
        
        # Convert to response format
        retrieved = [
            RetrievedMemory(
                memory=item['memory'],
                relevance_score=item['relevance_score'],
                thinker_relevance=item['thinker_relevance'],
                curator_relevance=item['curator_relevance'],
                explanation=item['explanation']
            )
            for item in top_memories
        ]
        
        logger.info(
            f"Proactive retrieval: {len(retrieved)}/{len(scored_memories)} memories "
            f"retrieved for context (top_k={request.top_k}, min_score={request.min_score})"
        )
        
        return ProactiveRetrievalResponse(
            memories=retrieved,
            context=request.context,
            total_available=len(scored_memories),
            retrieved_count=len(retrieved)
        )
        
    except Exception as e:
        logger.error(f"Proactive retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/retrieve", response_model=ProactiveRetrievalResponse)
async def proactive_retrieve_get(
    context: str = Query(..., description="Current conversation context"),
    conversation_id: Optional[str] = Query(None, description="Filter by conversation ID"),
    top_k: int = Query(5, ge=1, le=50, description="Number of memories to retrieve"),
    min_score: float = Query(0.3, ge=0.0, le=1.0, description="Minimum relevance score (lowered for better recall)"),
    db: MongoDB = Depends(get_db)
):
    """GET endpoint for proactive retrieval (convenience)"""
    request = ProactiveRetrievalRequest(
        context=context,
        conversation_id=conversation_id,
        top_k=top_k,
        min_score=min_score
    )
    return await proactive_retrieve(request, db)

