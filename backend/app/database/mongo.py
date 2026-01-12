"""MongoDB database connection and operations"""
from motor.motor_asyncio import AsyncIOMotorClient
from typing import List, Optional, Dict, Any
import logging
from datetime import datetime

from app.config import MONGO_URL, DB_NAME
from app.database.models import MemoryDocument, DecisionType

logger = logging.getLogger(__name__)


class MongoDB:
    """MongoDB connection manager"""
    
    def __init__(self):
        self.client: Optional[AsyncIOMotorClient] = None
        self.db = None
    
    async def connect(self):
        """Connect to MongoDB"""
        try:
            self.client = AsyncIOMotorClient(MONGO_URL)
            self.db = self.client[DB_NAME]
            # Test connection
            await self.client.admin.command('ping')
            logger.info(f"Connected to MongoDB: {DB_NAME}")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    async def close(self):
        """Close MongoDB connection"""
        if self.client:
            self.client.close()
            logger.info("MongoDB connection closed")
    
    async def store_memory(self, memory: MemoryDocument) -> str:
        """Store a memory document"""
        try:
            # Convert to dict and handle datetime
            doc = memory.model_dump()
            doc['timestamp'] = doc['timestamp'].isoformat() if isinstance(doc['timestamp'], datetime) else doc['timestamp']
            
            # Generate memory_id if not provided
            if not doc.get('memory_id'):
                doc['memory_id'] = f"{doc['conversation_id']}_{doc['turn_id']}_{int(datetime.utcnow().timestamp())}"
            
            result = await self.db.memories.insert_one(doc)
            logger.info(f"Stored memory: {doc['memory_id']}")
            return doc['memory_id']
        except Exception as e:
            logger.error(f"Failed to store memory: {e}")
            raise
    
    async def get_memories(
        self,
        page: int = 1,
        page_size: int = 50,
        conversation_id: Optional[str] = None,
        decision: Optional[DecisionType] = None
    ) -> tuple[List[Dict[Any, Any]], int]:
        """Get memories with pagination and filtering"""
        try:
            # Build query
            query = {}
            if conversation_id:
                query['conversation_id'] = conversation_id
            if decision:
                # Convert enum to string value for MongoDB query
                decision_value = decision.value if hasattr(decision, 'value') else str(decision)
                query['decision'] = decision_value
            
            # Get total count
            total = await self.db.memories.count_documents(query)
            
            # Get paginated results
            skip = (page - 1) * page_size
            cursor = self.db.memories.find(query, {"_id": 0}).skip(skip).limit(page_size).sort('timestamp', -1)
            memories = await cursor.to_list(length=page_size)
            
            # Convert ISO strings back to datetime
            for mem in memories:
                if isinstance(mem.get('timestamp'), str):
                    mem['timestamp'] = datetime.fromisoformat(mem['timestamp'])
            
            return memories, total
        except Exception as e:
            logger.error(f"Failed to get memories: {e}")
            raise
    
    async def get_memory_by_id(self, memory_id: str) -> Optional[Dict[Any, Any]]:
        """Get a specific memory by ID"""
        try:
            memory = await self.db.memories.find_one({"memory_id": memory_id}, {"_id": 0})
            if memory and isinstance(memory.get('timestamp'), str):
                memory['timestamp'] = datetime.fromisoformat(memory['timestamp'])
            return memory
        except Exception as e:
            logger.error(f"Failed to get memory {memory_id}: {e}")
            raise
    
    async def find_duplicate_memory(self, text: str, conversation_id: Optional[str] = None) -> Optional[Dict[Any, Any]]:
        """Check if a memory with the same text already exists"""
        try:
            query = {"text": text}
            if conversation_id:
                query["conversation_id"] = conversation_id
            
            memory = await self.db.memories.find_one(query, {"_id": 0})
            if memory and isinstance(memory.get('timestamp'), str):
                memory['timestamp'] = datetime.fromisoformat(memory['timestamp'])
            return memory
        except Exception as e:
            logger.error(f"Failed to check duplicate memory: {e}")
            raise
    
    async def delete_memory(self, memory_id: str) -> bool:
        """Delete a memory by ID"""
        try:
            result = await self.db.memories.delete_one({"memory_id": memory_id})
            if result.deleted_count > 0:
                logger.info(f"Deleted memory: {memory_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to delete memory {memory_id}: {e}")
            raise
    
    async def find_similar_memories(
        self,
        text: str,
        conversation_id: Optional[str] = None,
        similarity_threshold: float = 0.7,
        limit: int = 5
    ) -> List[Dict[Any, Any]]:
        """Find similar memories using word overlap and semantic similarity
        
        Args:
            text: Text to find similar memories for
            conversation_id: Optional filter by conversation
            similarity_threshold: Minimum similarity score (0.0-1.0)
            limit: Maximum number of results
        
        Returns:
            List of similar memories with similarity scores
        """
        try:
            import re
            
            # Extract words from input text
            text_words = set(re.findall(r'\b\w+\b', text.lower()))
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
                         'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
                         'i', 'you', 'he', 'she', 'it', 'we', 'they', 'this', 'that', 'my', 'your', 'his', 'her'}
            text_words = {w for w in text_words if w not in stop_words and len(w) > 2}
            
            if not text_words:
                return []
            
            # Build query
            query = {}
            if conversation_id:
                query['conversation_id'] = conversation_id
            query['decision'] = 'store'  # Only check stored memories
            
            # Get all stored memories
            cursor = self.db.memories.find(query, {"_id": 0})
            all_memories = await cursor.to_list(length=1000)  # Reasonable limit
            
            # Calculate similarity for each memory
            similar_memories = []
            for mem in all_memories:
                mem_text = mem.get('text', '')
                mem_words = set(re.findall(r'\b\w+\b', mem_text.lower()))
                mem_words = {w for w in mem_words if w not in stop_words and len(w) > 2}
                
                if not mem_words:
                    continue
                
                # Calculate Jaccard similarity (word overlap)
                intersection = len(text_words & mem_words)
                union = len(text_words | mem_words)
                jaccard = intersection / union if union > 0 else 0.0
                
                # Also check for phrase matches (2-word phrases)
                text_phrases = set()
                text_list = [w for w in re.findall(r'\b\w+\b', text.lower()) if w not in stop_words and len(w) > 2]
                for i in range(len(text_list) - 1):
                    text_phrases.add(f"{text_list[i]} {text_list[i+1]}")
                
                mem_phrases = set()
                mem_list = [w for w in re.findall(r'\b\w+\b', mem_text.lower()) if w not in stop_words and len(w) > 2]
                for i in range(len(mem_list) - 1):
                    mem_phrases.add(f"{mem_list[i]} {mem_list[i+1]}")
                
                phrase_overlap = len(text_phrases & mem_phrases)
                phrase_bonus = min(phrase_overlap * 0.1, 0.2)  # Up to 20% bonus
                
                # Combined similarity score
                similarity = jaccard + phrase_bonus
                
                if similarity >= similarity_threshold:
                    mem['similarity_score'] = similarity
                    similar_memories.append(mem)
            
            # Sort by similarity and return top results
            similar_memories.sort(key=lambda x: x.get('similarity_score', 0), reverse=True)
            return similar_memories[:limit]
            
        except Exception as e:
            logger.error(f"Failed to find similar memories: {e}")
            return []
    
    async def update_memory(self, memory_id: str, new_text: str, new_scores: Optional[Dict[str, float]] = None) -> bool:
        """Update an existing memory with new text and optionally new scores
        
        Args:
            memory_id: ID of memory to update
            new_text: New text content (merged/updated)
            new_scores: Optional new scores (thinker_score, curator_score, final_score)
        
        Returns:
            True if updated, False if not found
        """
        try:
            update_data = {
                "text": new_text,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            if new_scores:
                update_data.update(new_scores)
            
            result = await self.db.memories.update_one(
                {"memory_id": memory_id},
                {"$set": update_data}
            )
            
            if result.modified_count > 0:
                logger.info(f"Updated memory: {memory_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Failed to update memory {memory_id}: {e}")
            raise


# Global database instance
db_instance = MongoDB()


async def get_db() -> MongoDB:
    """Dependency to get database instance"""
    return db_instance
