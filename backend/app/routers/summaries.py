"""Rolling Summaries Endpoint - Create periodic summaries for long conversations"""
from fastapi import APIRouter, HTTPException, Depends
import logging
from typing import Optional, Dict, Any
from pydantic import BaseModel

from app.database.mongo import get_db, MongoDB
from app.database.models import DecisionType
from app.services.llm_service import get_llm_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/summaries", tags=["summaries"])


class SummaryRequest(BaseModel):
    """Request to create a summary"""
    conversation_id: str
    max_memories: int = 20  # Summarize last N memories


class SummaryResponse(BaseModel):
    """Response with summary"""
    summary: str
    memories_summarized: int
    conversation_id: str
    summary_id: str


@router.post("/create", response_model=SummaryResponse)
async def create_summary(
    request: SummaryRequest,
    db: MongoDB = Depends(get_db)
):
    """Create a rolling summary for a conversation
    
    This implements Mem0-style rolling summaries:
    - Summarizes recent memories into a concise summary
    - Stores summary as a special memory type
    - Can be retrieved instead of all individual memories
    
    Args:
        request: SummaryRequest with conversation_id and max_memories
        db: Database dependency
    
    Returns:
        SummaryResponse with the generated summary
    """
    try:
        # Get recent memories from the conversation
        memories, total = await db.get_memories(
            page=1,
            page_size=request.max_memories,
            conversation_id=request.conversation_id,
            decision=DecisionType.STORE
        )
        
        if not memories or len(memories) == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No memories found for conversation {request.conversation_id}"
            )
        
        # Sort by timestamp (oldest first for chronological summary)
        memories_sorted = sorted(memories, key=lambda x: x.get('timestamp', ''))
        
        # Extract memory texts
        memory_texts = [mem.get('text', '') for mem in memories_sorted if mem.get('text')]
        
        if not memory_texts:
            raise HTTPException(
                status_code=400,
                detail="No valid memory texts found to summarize"
            )
        
        # Create summary prompt
        memories_text = "\n".join([f"- {text}" for text in memory_texts])
        summary_prompt = (
            f"Create a concise summary of the following conversation memories. "
            f"Focus on key facts, important information, and context that would be useful for future conversations. "
            f"Keep it brief but comprehensive.\n\n"
            f"Memories:\n{memories_text}\n\n"
            f"Summary:"
        )
        
        # Generate summary using LLM
        try:
            llm_service = get_llm_service(provider="ollama", model="llama3.2")
            summary = llm_service.generate_response(summary_prompt, return_raw=False)
            if isinstance(summary, tuple):
                summary = summary[0]
            
            summary = summary.strip()
        except Exception as e:
            logger.error(f"LLM summary generation failed: {e}")
            # Fallback: simple concatenation
            summary = f"Summary of {len(memory_texts)} memories: " + ". ".join(memory_texts[:3]) + "..."
        
        # Store summary as a special memory
        from app.database.models import MemoryDocument
        from datetime import datetime
        
        summary_memory = MemoryDocument(
            conversation_id=request.conversation_id,
            turn_id=999999,  # Special turn_id for summaries
            text=f"[SUMMARY] {summary}",
            thinker_score=0.9,  # Summaries are highly important
            curator_score=0.9,
            final_score=0.9,
            decision=DecisionType.STORE,
            rationale="Rolling summary of conversation memories",
            metadata={"type": "summary", "memories_summarized": len(memories)}
        )
        
        summary_id = await db.store_memory(summary_memory)
        
        logger.info(
            f"Created summary for conversation {request.conversation_id}: "
            f"{len(memories)} memories summarized"
        )
        
        return SummaryResponse(
            summary=summary,
            memories_summarized=len(memories),
            conversation_id=request.conversation_id,
            summary_id=summary_id
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{conversation_id}")
async def get_latest_summary(
    conversation_id: str,
    db: MongoDB = Depends(get_db)
):
    """Get the latest summary for a conversation"""
    try:
        # Find summary memories (marked with [SUMMARY] prefix)
        memories, total = await db.get_memories(
            page=1,
            page_size=1,
            conversation_id=conversation_id,
            decision=DecisionType.STORE
        )
        
        # Find summary memory
        for mem in memories:
            if mem.get('text', '').startswith('[SUMMARY]'):
                return {
                    "summary": mem.get('text', '').replace('[SUMMARY]', '').strip(),
                    "summary_id": mem.get('memory_id'),
                    "created_at": mem.get('timestamp'),
                    "memories_summarized": mem.get('metadata', {}).get('memories_summarized', 0)
                }
        
        raise HTTPException(
            status_code=404,
            detail=f"No summary found for conversation {conversation_id}"
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get summary: {e}")
        raise HTTPException(status_code=500, detail=str(e))
