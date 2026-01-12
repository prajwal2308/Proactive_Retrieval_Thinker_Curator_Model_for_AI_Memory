"""Conversation Aliases Endpoint - Manage conversation IDs and aliases"""
from fastapi import APIRouter, HTTPException, Depends
import logging
from typing import Optional, Dict, Any, List
from fastapi import Query
from pydantic import BaseModel

from app.database.mongo import get_db, MongoDB
from app.database.models import DecisionType

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"])


class ConversationAlias(BaseModel):
    """Conversation alias model"""
    conversation_id: str
    alias: str
    description: Optional[str] = None
    created_at: Optional[str] = None


class ConversationAliasRequest(BaseModel):
    """Request to create/update alias"""
    conversation_id: str
    alias: str
    description: Optional[str] = None


class ConversationAliasResponse(BaseModel):
    """Response with alias info"""
    conversation_id: str
    alias: str
    description: Optional[str] = None
    memory_count: int = 0
    created_at: Optional[str] = None


class ConversationListResponse(BaseModel):
    """Response with list of conversations"""
    conversations: List[ConversationAliasResponse]
    total: int


@router.get("/list", response_model=ConversationListResponse)
async def list_conversations(
    db: MongoDB = Depends(get_db)
):
    """Get all conversations with their aliases and memory counts"""
    try:
        # Get all unique conversation IDs from memories
        conversation_ids = await db.db.memories.distinct("conversation_id")
        
        # Get aliases from database
        aliases_collection = db.db.conversation_aliases
        aliases = await aliases_collection.find({}, {"_id": 0}).to_list(length=1000)
        alias_map = {a.get('conversation_id'): a for a in aliases}
        
        # Build response with memory counts
        conversations = []
        for conv_id in conversation_ids:
            if not conv_id:
                continue
            
            # Get memory count for this conversation
            memory_count = await db.db.memories.count_documents({"conversation_id": conv_id})
            
            # Get alias if exists
            alias_info = alias_map.get(conv_id, {})
            
            conversations.append(ConversationAliasResponse(
                conversation_id=conv_id,
                alias=alias_info.get('alias', conv_id),  # Use alias or fallback to ID
                description=alias_info.get('description'),
                memory_count=memory_count,
                created_at=alias_info.get('created_at')
            ))
        
        # Sort by alias name
        conversations.sort(key=lambda x: x.alias.lower())
        
        return ConversationListResponse(
            conversations=conversations,
            total=len(conversations)
        )
        
    except Exception as e:
        logger.error(f"Failed to list conversations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/alias", response_model=ConversationAliasResponse)
async def create_or_update_alias(
    request: ConversationAliasRequest,
    db: MongoDB = Depends(get_db)
):
    """Create or update a conversation alias"""
    try:
        from datetime import datetime
        
        aliases_collection = db.db.conversation_aliases
        
        # Check if alias already exists for different conversation_id
        existing = await aliases_collection.find_one({"alias": request.alias})
        if existing and existing.get('conversation_id') != request.conversation_id:
            raise HTTPException(
                status_code=400,
                detail=f"Alias '{request.alias}' already exists for conversation {existing.get('conversation_id')}"
            )
        
        # Check if conversation_id already has an alias
        existing_conv = await aliases_collection.find_one({"conversation_id": request.conversation_id})
        
        alias_doc = {
            "conversation_id": request.conversation_id,
            "alias": request.alias,
            "description": request.description,
            "created_at": existing_conv.get('created_at') if existing_conv else datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat()
        }
        
        # Upsert (update if exists, insert if not)
        await aliases_collection.update_one(
            {"conversation_id": request.conversation_id},
            {"$set": alias_doc},
            upsert=True
        )
        
        # Get memory count
        memory_count = await db.db.memories.count_documents({"conversation_id": request.conversation_id})
        
        logger.info(f"Created/updated alias '{request.alias}' for conversation {request.conversation_id}")
        
        return ConversationAliasResponse(
            conversation_id=request.conversation_id,
            alias=request.alias,
            description=request.description,
            memory_count=memory_count,
            created_at=alias_doc.get('created_at')
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create/update alias: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class AutoSummarizeRequest(BaseModel):
    """Request to auto-summarize and name a conversation"""
    conversation_id: str


@router.post("/auto-summarize-and-name")
async def auto_summarize_and_name(
    request: AutoSummarizeRequest,
    db: MongoDB = Depends(get_db)
):
    """Auto-summarize a conversation and generate a name based on the summary
    
    This is called automatically when a conversation is created or has enough messages.
    """
    try:
        from app.routers.summaries import create_summary, SummaryRequest
        from app.services.llm_service import get_llm_service
        from datetime import datetime
        
        conversation_id = request.conversation_id
        
        # Get recent memories from the conversation
        memories, total = await db.get_memories(
            page=1,
            page_size=10,  # Get last 10 memories for summary
            conversation_id=conversation_id,
            decision=DecisionType.STORE
        )
        
        if not memories or len(memories) < 2:
            # Not enough memories to summarize
            return {
                "status": "skipped",
                "message": "Not enough memories to summarize (need at least 2)"
            }
        
        # Create summary
        summary_request = SummaryRequest(
            conversation_id=conversation_id,
            max_memories=min(len(memories), 10)
        )
        summary_response = await create_summary(summary_request, db)
        summary_text = summary_response.summary.replace('[SUMMARY]', '').strip()
        
        # Generate a short name from the summary (first 3-5 words or key topic)
        try:
            llm_service = get_llm_service(provider="ollama", model="llama3.2")
            name_prompt = (
                f"Based on this conversation summary, generate a short, descriptive name (2-4 words max):\n\n"
                f"Summary: {summary_text}\n\n"
                f"Name:"
            )
            name_response = llm_service.generate_response(name_prompt, return_raw=False)
            if isinstance(name_response, tuple):
                name_response = name_response[0]
            
            # Clean up the name (take first line, remove quotes, limit length)
            generated_name = name_response.strip().split('\n')[0].strip('"\'')
            if len(generated_name) > 50:
                generated_name = generated_name[:47] + "..."
        except Exception as e:
            logger.warning(f"Failed to generate name from LLM: {e}")
            # Fallback: use first few words of summary
            words = summary_text.split()[:4]
            generated_name = " ".join(words) if words else f"Conversation {conversation_id[-8:]}"
        
        # Create/update alias with generated name
        aliases_collection = db.db.conversation_aliases
        existing_conv = await aliases_collection.find_one({"conversation_id": conversation_id})
        
        alias_doc = {
            "conversation_id": conversation_id,
            "alias": generated_name,
            "description": summary_text[:200] if len(summary_text) > 200 else summary_text,  # Use summary as description
            "created_at": existing_conv.get('created_at') if existing_conv else datetime.utcnow().isoformat(),
            "updated_at": datetime.utcnow().isoformat(),
            "auto_generated": True
        }
        
        await aliases_collection.update_one(
            {"conversation_id": conversation_id},
            {"$set": alias_doc},
            upsert=True
        )
        
        logger.info(f"Auto-generated name '{generated_name}' for conversation {conversation_id}")
        
        return {
            "status": "ok",
            "conversation_id": conversation_id,
            "alias": generated_name,
            "summary": summary_text,
            "description": alias_doc.get('description')
        }
        
    except Exception as e:
        logger.error(f"Failed to auto-summarize and name conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/alias/{conversation_id}")
async def delete_alias(
    conversation_id: str,
    db: MongoDB = Depends(get_db)
):
    """Delete a conversation alias"""
    try:
        aliases_collection = db.db.conversation_aliases
        result = await aliases_collection.delete_one({"conversation_id": conversation_id})
        
        if result.deleted_count > 0:
            logger.info(f"Deleted alias for conversation {conversation_id}")
            return {"status": "ok", "message": "Alias deleted"}
        else:
            raise HTTPException(status_code=404, detail="Alias not found")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete alias: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    db: MongoDB = Depends(get_db)
):
    """Delete a conversation and all its memories
    
    This will:
    1. Delete all memories associated with the conversation
    2. Delete the conversation alias (if exists)
    
    Args:
        conversation_id: The conversation ID to delete
        db: Database dependency
    
    Returns:
        Status message with counts of deleted items
    """
    try:
        # 1. Delete all memories for this conversation
        memories_result = await db.db.memories.delete_many({"conversation_id": conversation_id})
        memories_deleted = memories_result.deleted_count
        
        # 2. Delete conversation alias (if exists)
        aliases_collection = db.db.conversation_aliases
        alias_result = await aliases_collection.delete_one({"conversation_id": conversation_id})
        alias_deleted = alias_result.deleted_count
        
        logger.info(f"Deleted conversation {conversation_id}: {memories_deleted} memories, {alias_deleted} alias")
        
        return {
            "status": "ok",
            "message": f"Conversation deleted",
            "memories_deleted": memories_deleted,
            "alias_deleted": alias_deleted
        }
        
    except Exception as e:
        logger.error(f"Failed to delete conversation {conversation_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/alias/{conversation_id}", response_model=ConversationAliasResponse)
async def get_alias(
    conversation_id: str,
    db: MongoDB = Depends(get_db)
):
    """Get alias for a conversation"""
    try:
        aliases_collection = db.db.conversation_aliases
        alias_doc = await aliases_collection.find_one({"conversation_id": conversation_id}, {"_id": 0})
        
        if not alias_doc:
            # Return default (conversation_id as alias)
            memory_count = await db.db.memories.count_documents({"conversation_id": conversation_id})
            return ConversationAliasResponse(
                conversation_id=conversation_id,
                alias=conversation_id,
                memory_count=memory_count
            )
        
        memory_count = await db.db.memories.count_documents({"conversation_id": conversation_id})
        
        return ConversationAliasResponse(
            conversation_id=conversation_id,
            alias=alias_doc.get('alias', conversation_id),
            description=alias_doc.get('description'),
            memory_count=memory_count,
            created_at=alias_doc.get('created_at')
        )
        
    except Exception as e:
        logger.error(f"Failed to get alias: {e}")
        raise HTTPException(status_code=500, detail=str(e))
